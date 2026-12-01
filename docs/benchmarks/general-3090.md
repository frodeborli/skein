# General-purpose performance on one RTX 3090: models Skein has no specialised kernels for

Round 100, 2026-11-30/12-01, measured: where Skein's time goes on the general path, a model whose architecture Skein has a model class
for, but no hand-written kernel or rule of its own. Round 101, 2026-12-01, fixed the first four mechanisms of the ranking ("Round 101"
below: the before and after table, from frozen builds). The specialised
kernels stay (the 27B and 35B-A3B rows of [qwen38-27b-3090.md](qwen38-27b-3090.md)).

## What was measured

| Model | Formats | Source |
|---|---|---|
| Llama-3.1-8B-Instruct | GGUF Q4_K_M, BF16, AutoAWQ int4 | `bartowski/Meta-Llama-3.1-8B-Instruct-GGUF`; BF16 from `unsloth/Llama-3.1-8B-Instruct` (the same weights: `meta-llama/Llama-3.1-8B-Instruct` is gated and our token has no access); `hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4` |
| Mistral-7B-Instruct-v0.3 | GGUF Q4_K_M, BF16, AutoAWQ int4 | `bartowski/...-GGUF`, `mistralai/Mistral-7B-Instruct-v0.3`, `solidrust/Mistral-7B-Instruct-v0.3-AWQ` |
| Qwen3-8B | GGUF Q4_K_M, BF16, AutoAWQ int4 | `Qwen/Qwen3-8B-GGUF`, `Qwen/Qwen3-8B`, `Qwen/Qwen3-8B-AWQ` |
| Gemma-3-12B-it | GGUF Q4_K_M | `ggml-org/gemma-3-12b-it-GGUF` |

Not measured, and why:
- **Gemma-3-12B BF16**: 24 GB of weights; it does not fit the card. Skein has no builder for the safetensors `gemma3` model type either (GGUF only).
- **Phi-4-mini** (`phi3`): no Skein builder for the model type. The Llama class reads a fused qkv_proj (Phi-3), but not Phi-4-mini's partial rotary dimension.
- **A non-Qwen MoE in 24 GB** (OLMoE-1B-7B, gpt-oss-20b; Mixtral does not fit): no Skein builder for any of them. Qwen3MoE is the only
  mixture-of-experts class besides Qwen3.5's.

Contenders:
- **Skein**, ggml-cuda, the default options, `Skein\models\load()` and the `Generator`. GGUF files compute in Float32 with the file's block
  formats and numerics `auto` (llama.cpp's Q8_1 activations). Model directories hold their dense weights in the checkpoint's dtype (BF16),
  4-bit checkpoints in Float16, activations in Float32.
- **llama.cpp** at the commit Skein's ggml is pinned to (`1269cb1ff`, build 10259), a scratch build: `llama-batched-bench` (`-fa on -npp 128
  -ntg 128 -npl 1,4,8,16,32`) and `llama-bench` (`-p 512,4096 -n 0`), on the GGUF files and on BF16 GGUFs converted from the BF16
  checkpoints with the same commit's `convert_hf_to_gguf.py`.
- **vLLM 0.26.0** (CUDA graphs, no prefix caching) on the BF16 and AWQ checkpoints.

Protocol (`tools/benchmarks/general/`): every run under the GPU lock, NUMA node 0, MemoryMax 40G. Three rounds, the contenders taking turns
model by model (`runs/r100/tables.sh`), medians of the three. Decode: B sequences of their own 128-token prompt (Tiny Shakespeare from 32
offsets, the model's own tokenizer), 128 new tokens each; the aggregate tokens/s from the moment every sequence has its first token
(llama.cpp's S_TG). Prefill: one prompt of 512 and of 4,096 tokens, the second of two runs, tokens/s of the prompt. Skein ran from a frozen
copy of commit 2ef65b5 (`runs/r100/freeze.sh`).

## Correctness first: five bugs on the general path

Before any timing, every model and format was checked: Skein's greedy tokens for eight prompts (128 new tokens each,
`tools/benchmarks/general/compare.php`) against llama.cpp's for a GGUF file and vLLM's for a model directory. The contract is
`greedy_agrees()`'s: the same tokens, or a first difference where the reference's two best logits are within two BFloat16 ulps of its best
(a near-tie). The check found five bugs. Each is fixed in this round and has a regression test that fails without the fix.

| # | What failed | Cause | Fix | Test |
|---|---|---|---|---|
| 1 | Every BF16 checkpoint on ggml: the process aborted | ggml's `set_rows` asserts on a BFloat16 source (the keys and values written into BF16 caches) | through Float32 | tests/ggml/bfloat16_rows.phpt |
| 2 | Every AutoAWQ checkpoint (all three AWQ models here): "a block-quantised weight that is not in host memory" | the weight was rounded to Float16 (the held dtype) and widened again: no longer the block weight the plugin reads | a block or layout weight read in the compute dtype at once; AWQ/GPTQ blocks take the Q8_1 activation under `auto`; the loader converts them in parallel (3 minutes of one core for an 8B before, about 20 s now) | skein-std QuantizedTest round 100 (llama-tiny written as AutoAWQ, every ggml device) |
| 3 | Gemma-3-12B GGUF left llama.cpp's tokens where its two best logits were 0.3 to 0.8 apart | the file's `rope.scaling` (linear, factor 8, the global layers) was ignored | `rope_freq_factors()`: default, llama3 and linear; any other type (yarn, ...) is refused instead of ignored | ModelsTest round 100 (unit), GgufModelsTest (the 12B against llama.cpp: mean logit difference 0.20 with, 0.44 without) |
| 4 | BF16 or F32 key/value caches on ggml-cuda: NaN logits from about 2,300 positions (every BF16 checkpoint at long context; the 4,096-token prefill) | flash attention converts non-F16 keys and values into memory after its result, sized when the graph is laid out; with `attention_length` "used" the layout was made at the first chunk's length and kept for longer ones, and the conversion wrote past it | the length views laid out whole, cut again after | tests/ggml/attention_len_layout.phpt (fails on ggml-cuda without the fix: off by 1.08); ModelsTest Llama 3.2 1B (BF16 and F32 caches at 2,300 and 4,000 positions) |
| 5 | A prefill chunk at the start of a long cache, head dimension 64 or more: ggml-vulkan off by 0.5, ggml-metal off by 0.47 (F32) or NaN (BF16) | ggml-vulkan reads the cut mask at its row length, not its stride; ggml-metal's flash attention over the cut views is wrong | a contiguous copy of the cut mask on Vulkan; the whole cache on Metal | tests/ggml/attention_len_bf16.phpt (fails without the fix on both) |

Which releases had them: 0.1.0-beta1 and std-0.1.0-beta1 (2026-11-24) have all five. Llama 3's own rotary scaling (`rope_type` llama3) was
applied before this round, from config.json since 2716f5c (2026-11-11) and from a GGUF file's `rope_freqs`: a new long-context check
(ModelsTest, Llama-3.1-8B BF16 at 16,000 tokens of real text, teacher-forced along llama.cpp's greedy tokens on the BF16 GGUF) gives a mean
logit difference of 0.013 against a top logit of 24.8, every token llama.cpp's; without the scaling the difference is 1.39. A configuration
whose `rope_scaling` is null (Qwen3-8B) loads as before; yarn is refused only where it is set.

After the fixes, every model and format keeps the contract except one position of Mistral-7B AWQ (prompt 3, token 12: the reference's two
best logits 0.39 apart, the near-tie threshold 0.25). It is numerics, not a bug: with the AWQ weights dequantised exactly to a dense F16
checkpoint, Skein follows vLLM's tokens through all 16 there. The AWQ path under `auto` differs by two approximations: the loader's Q4_1
blocks hold the zero point as m = -z s rounded to Float16, and the activation is Q8_1.

Two more correctness findings came out of the gates around these runs (round 100's later commits):
- **A dropped model kept its device memory.** `unset($model)` (and its Generator) left the weights on the card until PHP's cycle collector
  happened to run, and in the default project until a later compile ran out of memory: the Generator's step-graph closure held `$this`;
  25 expression classes held themselves in a result property (AddRmsNorm, used by every Qwen3.5 layer, Sort, Svd, the FFTs ...), Qr and
  Checkpoint too, and closures that expression constructors give to Scan and CustomVjp were bound to `$this`; a named graph of the default
  project did not trim the plan cache when it went. Now the card is free at once (ModelsTest and ProjectTest round 100; the 12B test had
  left 7.5 GB on the card for the tests after it).
- **The default Q4_K path is not deterministic from run to run.** The plugin's own Q4_K product (3 to 32 rows: a prompt's short chunks,
  decoding 4 to 32 sequences) adds its K slices' sums with atomicAdd. Their order changes the last bits, and the next layers' Q8_1
  activations amplify them: three runs of Qwen3-8B Q4_K_M in one process, teacher-forced, differ by up to 0.5 in their logits. That is
  what broke the contract once (Qwen3-8B, prompt 7, token 19, gap 0.28) in the gate run where the development run kept it. With every own
  kernel off, or `q4k_mma_sums: 'ordered'` (new this round), or a deterministic plan, runs are bit-identical. Ordered sums cost:

| Q4_K_M model | B=1 | B=8 | B=16 | prefill 512 |
|---|---|---|---|---|
| Llama-3.1-8B | +2.1% | -11.7% | -18.2% | -0.6% |
| Mistral-7B-v0.3 | +2.0% | -12.8% | -18.9% | +0.1% |
| Qwen3-8B | +1.9% | -11.2% | -16.3% | -0.7% |
| Gemma-3-12B | -0.1% | -11.0% | -17.1% | -0.6% |
| Qwen3.8-27B | +2.2% | -10.9% | -17.0% | +0.3% |

  (`runs/r100/detcost`, medians of three, interleaved.) Atomic sums stay the default for now: a known gap, see the mechanisms below.

## The table

Decode: aggregate tokens/s at B sequences. Prefill: prompt tokens/s. Medians of three rounds (`runs/r100/tables`, `table.php`). Q4_K_M rows:
Skein and llama.cpp on the same file. BF16 rows: Skein on the checkpoint, llama.cpp on its BF16 GGUF, vLLM on the checkpoint. AWQ rows:
Skein and vLLM on the AutoAWQ checkpoint (vLLM runs it with its Marlin kernel).

| model, format | contender | B=1 | B=4 | B=8 | B=16 | B=32 | prefill 512 | prefill 4,096 |
|---|---|---|---|---|---|---|---|---|
| gemma3-12b-gguf | Skein | 87.0 | 272 | 444 | 788 | 1,099 | 2,233 | 2,452 |
| gemma3-12b-gguf | llama.cpp | 85.3 | 203 | 251 | 731 | 1,138 | 2,890 | 3,157 |
| llama31-8b-awq | Skein | 147 | 463 | 669 | 1,058 | 1,184 | 3,335 | 3,751 |
| llama31-8b-awq | vLLM | 143 | 556 | 1,049 | 1,861 | 2,741 | 4,523 | 4,527 |
| llama31-8b-bf16 | Skein | 56.5 | 188 | 338 | 543 | 574 | 1,535 | 1,677 |
| llama31-8b-bf16 | llama.cpp | 54.5 | 209 | 405 | 739 | 1,224 | 3,450 | 3,844 |
| llama31-8b-bf16 | vLLM | 51.2 | 196 | 381 | 710 | 1,422 | 4,168 | 4,557 |
| llama31-8b-gguf | Skein | 135 | 441 | 722 | 1,263 | 1,772 | 2,413 | 2,643 |
| llama31-8b-gguf | llama.cpp | 140 | 343 | 417 | 1,222 | 1,984 | 4,613 | 4,820 |
| mistral-7b-v03-awq | Skein | 152 | 488 | 687 | 1,083 | 1,210 | 3,368 | 3,797 |
| mistral-7b-v03-awq | vLLM | 164 | 632 | 1,192 | 2,083 | 2,985 | 4,501 | 4,505 |
| mistral-7b-v03-bf16 | Skein | 57.4 | 192 | 344 | 551 | 582 | 1,545 | 1,679 |
| mistral-7b-v03-bf16 | llama.cpp | 57.4 | 220 | 431 | 792 | 1,314 | 3,508 | 3,842 |
| mistral-7b-v03-bf16 | vLLM | 53.8 | 205 | 399 | 742 | 1,497 | 4,179 | 4,539 |
| mistral-7b-v03-gguf | Skein | 143 | 471 | 786 | 1,324 | 1,838 | 2,392 | 2,653 |
| mistral-7b-v03-gguf | llama.cpp | 149 | 364 | 441 | 1,316 | 2,167 | 4,628 | 4,823 |
| qwen3-8b-awq | Skein | 137 | 431 | 631 | 988 | 1,106 | 3,235 | 3,654 |
| qwen3-8b-awq | vLLM | 132 | 511 | 969 | 1,734 | 2,625 | 4,470 | 4,502 |
| qwen3-8b-bf16 | Skein | 55.5 | 180 | 322 | 513 | 542 | 1,501 | 1,636 |
| qwen3-8b-bf16 | llama.cpp | 53.3 | 201 | 389 | 711 | 1,039 | 3,378 | 3,736 |
| qwen3-8b-bf16 | vLLM | 49.9 | 198 | 386 | 712 | 1,355 | 4,133 | 4,491 |
| qwen3-8b-gguf | Skein | 129 | 418 | 684 | 1,190 | 1,679 | 2,310 | 2,569 |
| qwen3-8b-gguf | llama.cpp | 133 | 334 | 406 | 1,156 | 1,853 | 4,402 | 4,646 |

Read by format:
- **Q4_K_M**: decode is level with llama.cpp at B = 1, 16 and 32 (within 7%), ahead at 4 and 8 (llama.cpp's MMQ at 4 to 8 rows is slow
  on this card; Skein's own Q4_K product covers them). Prefill is half of llama.cpp's (Llama-3.1-8B: 2,413 against 4,613 at 512).
- **BF16**: B = 1 is level with both (it is the weights' bandwidth). From B = 16 Skein falls behind and stops scaling: 574 at B = 32
  against 1,224 (llama.cpp) and 1,422 (vLLM). Prefill is less than half (1,535 against 3,450 and 4,168).
- **AutoAWQ**: B = 1 is level with vLLM; from B = 8 Skein has 55 to 65% of vLLM's decode, 40 to 45% at B = 32; prefill 74%.

## The specialised models with every own kernel off

The same protocol on the models Skein has kernels of its own for, with the defaults and with every own kernel off (the generic path:
`{"awq_kernel":"off","q4k_mma":"off","quant_head":"off","attn_decode":"off","gdn_slots":"off","conv_slots":"off","add_norm":"off",
"linear_kernel":"off","attention_kernel":"off", ...}`; `runs/r100/generic`). The 27B rows stop at B = 16 (what fits).

| model, format | contender | B=1 | B=4 | B=8 | B=16 | B=32 | prefill 512 | prefill 4,096 |
|---|---|---|---|---|---|---|---|---|
| qwen35-0.8b | Skein, defaults | 405 | 1,150 | 1,976 | 2,885 | 3,915 | 9,370 | 16,595 |
| qwen35-0.8b | Skein, own kernels off | 310 | 781 | 1,154 | 1,489 | 1,797 | 9,225 | 11,758 |
| qwen38-27b-awq | Skein, defaults | 45.4 | 154 | 284 | 427 | – | 897 | 1,043 |
| qwen38-27b-awq | Skein, own kernels off | 38.4 | 104 | 139 | 199 | – | 927 | 1,115 |
| qwen38-27b-gguf | Skein, defaults | 37.3 | 138 | 231 | 377 | – | 871 | 1,000 |
| qwen38-27b-gguf | Skein, own kernels off | 35.9 | 84.0 | 105 | 192 | – | 865 | 995 |
| qwen38-35b-a3b-gguf | Skein, defaults | 152 | 349 | 465 | 569 | 649 | 735 | 819 |
| qwen38-35b-a3b-gguf | Skein, own kernels off | 142 | 250 | 303 | 363 | 401 | 739 | 817 |

Every one of these keeps the greedy contract with the own kernels off as with them on (`correct-generic.sh`: the 0.8B and the 27B AWQ
against vLLM, the 27B and 35B-A3B Q4_K_M against llama.cpp). The own kernels are worth 1.3x (B = 1, 27B AWQ: 45.4 against 38.4) to 2.2x
(B = 16, 27B AWQ: 427 against 199) of decode from B = 4; prefill is the same within 7%, except the 0.8B at 4,096 tokens (16,595 against
11,758: its attention and gated-delta kernels). What the generic path lacks at B >= 4 is mostly the batched 4-bit product (ggml's MMQ at
4 to 16 rows) and the slot-pool decode attention: the same two mechanisms as on the general models below.

## Where the time goes: Llama-3.1-8B

nsys traces (`runs/r100/prof.sh`, `tools/benchmarks/general/prof.py`) of the same command at two lengths (32 and 160 new tokens; two and
three 4,096-token prefill runs): the difference is the work of 128 decode steps or one prefill, without loading, compiling and warm-up. Per
decode step (B tokens) or per prefill; GPU idle is the wall time of the table minus the GPU's busy time.

| Llama-3.1-8B | kernels | GPU busy | wall | GPU idle | largest classes (ms) |
|---|---|---|---|---|---|
| Q4_K_M, B=1, Skein | 732 | 6.85 ms | 7.41 ms | 8% | Q4_K products 4.20, Q6_K 1.53, norms 0.35, activation quantize 0.28 |
| Q4_K_M, B=1, llama.cpp | 614 | 6.78 ms | 7.14 ms | 5% | Q4_K 4.25, Q6_K 1.54, norms 0.38, activation quantize 0.29 |
| Q4_K_M, B=16, Skein | 998 | 10.16 ms | 12.67 ms | 20% | own Q4_K (F16 MMA) 5.53, Q6_K 2.43, decode attention 0.76, copies 0.45 |
| Q4_K_M, B=16, llama.cpp | 1,029 | 12.21 ms | 13.09 ms | 7% | Q4_K (MMQ) 7.66, Q6_K 2.41, attention 1.08 |
| Q4_K_M, prefill 4,096, Skein | 11,748 | 1,001 ms | 1,550 ms | 35% | Q4_K 541, copies and casts 181 (cpy_f32_q 136), Q6_K 112, attention 79 |
| Q4_K_M, prefill 4,096, llama.cpp | 7,102 | 828 ms | 850 ms | 3% | Q4_K 541, Q6_K 103, attention 82 |
| BF16, B=1, Skein | 746 | 17.87 ms | 17.70 ms | 0% | BF16 products 16.15, copies and casts 0.80 |
| BF16, B=1, llama.cpp | 421 | 18.03 ms | 18.35 ms | 2% | BF16 products 17.35 |
| BF16, B=16, Skein | 1,016 | 28.56 ms | 29.47 ms | 3% | BF16 products 17.17, copies and casts 9.82 (get_rows 5.58, convert 3.49) |
| BF16, B=16, llama.cpp | 580 | 20.83 ms | 21.65 ms | 4% | BF16 products 18.98, attention 1.08 |
| BF16, prefill 4,096, Skein | 8,866 | 2,398 ms | 2,442 ms | 2% | Float32 GEMM (cuBLAS sgemm) 1,750, convert 453, attention 77 |
| BF16, prefill 4,096, llama.cpp | 5,824 | 1,041 ms | 1,066 ms | 2% | BF16 tensor-core GEMM 466, Float32 GEMM 392 (the head), attention 76 |

vLLM: its engine runs in a child process, and nsys 2022.4 on this machine did not give comparable differences of its traces (the counts of
the two lengths cancelled); from the traces it did record, a decode step is one CUDA graph launch, its products Marlin (AWQ) or cuBLAS BF16
GEMMs with tensor cores. Its numbers here are the table's only.

## Round 101: the general mechanisms

Round 101, 2026-12-01, fixed the mechanisms ranked below in their order. Every row: the round 100 frozen build (2ef65b5) and the round 101 frozen build (`runs/r101/frozen`) in turn, three rounds, medians (`runs/r101/skt.sh`, `table.php`; the GGUF rows of round 101 again after ef80465, `skt2.sh`). The contenders are round 100's medians (same machine, same pins). Skein's prefill is now timed from the prompt to its first token by generate() (round 100: feed() and one step after it).

| model, format | contender | B=1 | B=4 | B=8 | B=16 | B=32 | prefill 512 | prefill 4,096 |
|---|---|---|---|---|---|---|---|---|
| gemma3-12b-gguf | Skein r100 | 87.1 | 272 | 445 | 790 | 1,100 | 2,220 | 2,424 |
| gemma3-12b-gguf | **Skein r101** | 85.9 | 269 | 441 | 783 | 1,093 | 2,475 | 2,487 |
| gemma3-12b-gguf | llama.cpp | 85.3 | 203 | 251 | 731 | 1,138 | 2,890 | 3,157 |
| llama31-8b-awq | Skein r100 | 146 | 464 | 670 | 1,060 | 1,182 | 3,308 | 3,723 |
| llama31-8b-awq | **Skein r101** | 145 | 464 | 671 | 1,059 | 1,182 | 3,674 | 3,847 |
| llama31-8b-awq | vLLM | 143 | 556 | 1,049 | 1,861 | 2,741 | 4,523 | 4,527 |
| llama31-8b-bf16 | Skein r100 | 56.5 | 188 | 339 | 544 | 574 | 1,534 | 1,663 |
| llama31-8b-bf16 | **Skein r101** | 57.6 | 209 | 404 | 723 | 1,175 | 3,514 | 3,710 |
| llama31-8b-bf16 | llama.cpp | 54.5 | 209 | 405 | 739 | 1,224 | 3,450 | 3,844 |
| llama31-8b-bf16 | vLLM | 51.2 | 196 | 381 | 710 | 1,422 | 4,168 | 4,557 |
| llama31-8b-gguf | Skein r100 | 135 | 444 | 724 | 1,261 | 1,780 | 2,410 | 2,607 |
| llama31-8b-gguf | **Skein r101** | 133 | 442 | 721 | 1,263 | 1,758 | 3,593 | 3,760 |
| llama31-8b-gguf | llama.cpp | 140 | 343 | 417 | 1,222 | 1,984 | 4,613 | 4,820 |
| mistral-7b-v03-awq | Skein r100 | 152 | 489 | 689 | 1,084 | 1,211 | 3,345 | 3,742 |
| mistral-7b-v03-awq | **Skein r101** | 150 | 488 | 687 | 1,078 | 1,210 | 3,689 | 3,863 |
| mistral-7b-v03-awq | vLLM | 164 | 632 | 1,192 | 2,083 | 2,985 | 4,501 | 4,505 |
| mistral-7b-v03-bf16 | Skein r100 | 57.5 | 192 | 344 | 551 | 583 | 1,541 | 1,664 |
| mistral-7b-v03-bf16 | **Skein r101** | 58.5 | 213 | 412 | 735 | 1,208 | 3,538 | 3,713 |
| mistral-7b-v03-bf16 | llama.cpp | 57.4 | 220 | 431 | 792 | 1,314 | 3,508 | 3,842 |
| mistral-7b-v03-bf16 | vLLM | 53.8 | 205 | 399 | 742 | 1,497 | 4,179 | 4,539 |
| mistral-7b-v03-gguf | Skein r100 | 144 | 472 | 786 | 1,328 | 1,895 | 2,403 | 2,613 |
| mistral-7b-v03-gguf | **Skein r101** | 142 | 467 | 778 | 1,316 | 1,814 | 3,610 | 3,772 |
| mistral-7b-v03-gguf | llama.cpp | 149 | 364 | 441 | 1,316 | 2,167 | 4,628 | 4,823 |
| qwen3-8b-awq | Skein r100 | 137 | 431 | 631 | 991 | 1,106 | 3,234 | 3,600 |
| qwen3-8b-awq | **Skein r101** | 135 | 435 | 637 | 989 | 1,104 | 3,636 | 3,705 |
| qwen3-8b-awq | vLLM | 132 | 511 | 969 | 1,734 | 2,625 | 4,470 | 4,502 |
| qwen3-8b-bf16 | Skein r100 | 55.5 | 180 | 322 | 510 | 543 | 1,498 | 1,620 |
| qwen3-8b-bf16 | **Skein r101** | 56.2 | 201 | 390 | 701 | 1,013 | 3,451 | 3,632 |
| qwen3-8b-bf16 | llama.cpp | 53.3 | 201 | 389 | 711 | 1,039 | 3,378 | 3,736 |
| qwen3-8b-bf16 | vLLM | 49.9 | 198 | 386 | 712 | 1,355 | 4,133 | 4,491 |
| qwen3-8b-gguf | Skein r100 | 129 | 419 | 684 | 1,192 | 1,670 | 2,300 | 2,532 |
| qwen3-8b-gguf | **Skein r101** | 127 | 418 | 681 | 1,184 | 1,652 | 3,453 | 3,621 |
| qwen3-8b-gguf | llama.cpp | 133 | 334 | 406 | 1,156 | 1,853 | 4,402 | 4,646 |

What changed, and why (each with a test):

1. **Half-precision weights at prefill** (mechanism 1). At matmul precision `medium`, the default under prefer `speed`, a product of a BFloat16 weight with more than 16 rows takes a BFloat16 activation with Float32 sums: the plugin's staged product (cuBLAS on the tensor cores) instead of ggml's Float32 cuBLAS, which converted the whole weight to Float32 every run. `highest` (prefer `accuracy`), `exact` numerics and deterministic plans keep the Float32 product (tests/ggml/bf16_linear.phpt, 32 and 300 rows on every device). BF16 prefill: 2.29x at 512 tokens, 2.23x at 4,096 (Llama-3.1-8B: 1,534 → 3,514 and 1,663 → 3,710), level with llama.cpp. Every GEMM of the prefill now runs at 60 to 70 TFLOPS (the card's tensor-core peak with Float32 sums); what is left to vLLM is outside the products.
2. **BF16 caches** (mechanism 2). The decode attention reads Float16 pools on the tensor cores; a BFloat16 checkpoint of the Llama class now keeps Float16 caches when `Llama::kvBound()`, a bound of every key and value from its weights (RMSNorm gain times the projection rows' norms times sqrt(hidden), plus the biases; Qwen3's k_norm; the rotary pairs and rope_attn_factor), is within Float16's range (415, 535 and 4,230 for the three models). A layout it does not model (a fused qkv_proj, quantised weights) keeps BFloat16 caches. `explain()` says which, and why (QuantizedTest round 101, a bias alone past the range included). And at `medium` a BF16 batch of more than 16 rows no longer runs in passes of 16 sequences (each pass read every weight): B = 32 574 → 1,175, with llama.cpp's 1,224.
3. **Host time** (mechanism 3). The host lookup of a prompt's embedding rows (a GGUF model's quantised table stays in host memory) dequantised them on one thread through the per-element conversion: 63 ms a 512-token chunk with the GPU idle. Now over threads (up to 16) and without the per-element dispatch: 7 ms (tests/ggml/lookup_tables_many_rows.phpt). And generate() takes the first token from the prompt's last chunk: no run of the last prompt token alone, one decoder run fewer a generate() (ModelsTest round 101). Q4_K_M prefill: 2,410 → 3,595 at 512. Not done: the chunks still synchronise one by one, and a batched decode step still has about 2 ms of host time at B = 16 (15%: 16 calls, each with its 64 state tensors, coalesced call by call).
4. **Ordered Q4_K sums** (mechanism 4). The ordered form already wrote per-slice partial sums and reduced them in one pass; it now takes 4 superblocks a block's slice (2 past 16 rows), 4 times fewer partials. Cost against atomicAdd: 12% / 17% → 8.5% / 9.6% at B = 8 / 16, B = 1 and prefill unchanged. Not within 2%: the kernel itself runs 31 → 35 µs with partial stores instead of atomics whatever the grouping, so atomic stays the default and `q4k_mma_sums: 'ordered'` is the opt-in (bit-identical runs, tests/ggml/q4k_sums_deterministic.phpt).
5. Mechanism 5 (the AWQ product at 8 to 32 rows) and the prefill copies were not reached.

Gates on ef80465 (`runs/r101/gates.out`; the Mac on the same commit, `runs/r101/mac-r101.out`): green but for two rows, both explained. The
memory gate's lookup row for the untied Qwen3-0.6B on ggml-vulkan held 4 bytes more than the table with lookup_tables "device": ggml-vulkan's
NaN constant for a cast to BFloat16, which the rule's form no longer needs since its caches are Float16 (the check, `runs/r100/lookups.php`,
now allows the device form's own scalar constants, at most 16 bytes; rerun green). The Qwen3.5 recipe gate's 27B Q4_K_M row at one row
differed once at step 44; twice again it was identical: its prompt's products of 3 to 32 rows are the own Q4_K product's atomic sums
(mechanism 6).

16-bit activations between operations were measured, not done: on SDXL (nsys, 1024 x 1024) the norms and elementwise kernels are about 20% of the kernel time, and about half of that would go: 8 to 11%. The rest of SDXL's gap to diffusers is the convolutions (43% of the kernel time) and the products (about 1,000 of 3,668 ms) against cuDNN's and cuBLAS's Float16 end to end. Diffusion did not move this round (its products already took Float16 weights staged).

Greedy contract, the round 101 frozen build (`runs/r101/correct.out`, `long.out`):
- Short prompts against the references: kept on every model and format but two AutoAWQ checkpoints. Mistral-7B AWQ was outside in round 100 already (now prompt 1 token 42, the reference's two best 0.75 apart); Qwen3-8B AWQ is outside once (prompt 0 token 97, 0.39), kept in round 100. Round 101's AWQ tokens agree with vLLM's much longer than round 100's (Llama-3.1-8B AWQ 387 → 597 equal positions, Qwen3-8B AWQ 456 → 667: the first token now comes from the prefill's last row, as vLLM's does), and the break is counted as a break, attributed to the AWQ zero points' known gap (mechanism 8), reached later in the sequence.
- Long prompts (512, 128 x 6 and 1,024 tokens: the prefill's products of many rows): BF16 Mistral and Qwen3 against vLLM kept, Llama-3.1-8B BF16 outside once (prompt 1 token 36, 0.1875 against a 0.125 near-tie; Float32 caches give the same tokens: provisionally BFloat16 numerics, to be checked again with the Q4_K_M break below, which is Llama-only too). Q4_K_M Mistral and Qwen3 against llama.cpp kept; **Llama-3.1-8B Q4_K_M outside** (prompt 1 token 45, 0.51; prompt 5 token 2, 0.37): deterministic (ordered sums give the same tokens), the same at prefill chunks of 64, 512 and 4,096, at B = 1 (not the own Q4_K product), and round 100's frozen build is outside too (prompt 1 token 14, 0.55). A correctness bug until shown otherwise (Mistral and Qwen3 keep the contract), from before this round, found by the new long-prompt runs; round 102's first item. What Llama 3.1 has and they do not is the llama3 rope scaling (the GGUF's rope_freqs, the checkpoint's rope_scaling through our llama3_freq_factors()): first whether the GGUF path applies rope_freqs once and as a divisor, as llama.cpp does, and whether BF16 and GGUF agree; then per-layer hidden states against llama.cpp's on prompt 5 up to token 2.

## Round 102: the Llama-3.1-8B Q4_K_M long-prompt break

Round 101's contract run found Llama-3.1-8B Q4_K_M outside the greedy contract against llama.cpp on long-prompt prompts 1 and 5. Round 102
traced it (`runs/r102`), with llama.cpp's own tensors from its eval callback (a small program against the pinned build's library):
- The rotary scaling is right: the GGUF's rope_freqs and `rope_freq_factors()` of the checkpoint's llama3 rope_scaling agree to 2e-7, the
  GGUF configuration has no second scaling, and both are divisors (ModelsTest round 102).
- On prompt 5's 128 tokens, layer 0's attn_norm and its V projection (Q6_K) are bit-identical to llama.cpp's; its K projection (Q4_K) is
  not. Against the product in float64 of the same dequantised weight: Skein (numerics `auto`, Q8_1 activations) is 0.15% off, `exact` 0.025%;
  llama.cpp's is 0.16% at 8 rows but 0.50 to 0.57% from 32 rows on (its batched path for this weight). The layers' differences grow from there
  (7% at layer 31), and they are llama.cpp's rather than Skein's.
- Prompt 5, token 2: Skein with Float32 activations (`exact`) puts 374 ahead of 596 by 0.13, llama.cpp by 0.37 (GPU) and 0.71 (CPU), Skein
  `auto` behind by 0.004 when the whole prompt is one chunk (ahead by 0.32 in chunks of 64). Prompt 1, token 45: `exact` puts 1790 ahead of
  7000 by 0.03; llama.cpp itself picks 7000 by 0.51 decoding token by token, as the reference did, and 1790 by 0.44 with the same tokens in
  one batch.
So both are near-ties where llama.cpp's own results move by more than the contract's 0.25 with how it batches; the reference's gap is not
the true one. Not a Skein bug; the break is recorded as it is (the contract's thresholds unchanged). The Llama-3.1-8B BF16 break against
vLLM (prompt 1, token 36: Skein 892 ahead of 4689 by 0.056, vLLM behind by 0.1875) is a different kind (BFloat16 activations on both
sides) and stays provisional; its Float32-product check did not fit the 40 GB cap (the weights widened in host memory).

## The mechanisms, ranked

General mechanisms (no model-specific or device-specific rule), by the share of Skein's time they account for where they apply, with the
gap to the best contender they explain:

1. **Dense half-precision weights multiplied in Float32 at prefill** (BF16 and F16 checkpoints, any model). The activation is Float32, so
   ggml converts each BF16 weight to Float32 (453 ms) and runs cuBLAS sgemm (1,750 ms): 92% of a 4,096-token prefill of Llama-3.1-8B BF16.
   llama.cpp converts the activation to BF16 and runs a tensor-core GEMM (466 ms). Fix direction: products of half-precision weights with
   many rows take a half-precision activation (Float32 sums), the numerics `mixed` already allows. Worth about 2.3x of BF16 prefill.
   **Round 101: done** (2.29x and 2.23x).
2. **The slot pool's caches gathered and converted at every batched decode step** (any checkpoint whose caches are BFloat16, i.e. every
   BF16 model directory). The own decode attention reads Float16 and Float32 pools; a BF16 pool falls back to get_rows of every row's cache
   (5.58 ms) and a conversion (3.49 ms) a step: 33% of a B = 16 step of Llama-3.1-8B BF16, the whole gap to llama.cpp (29.5 against 21.7 ms).
   It grows with B and the context, which is why BF16 stops scaling at B = 32. Fix direction: BF16 pools in the decode attention (or F16
   caches for BF16 checkpoints, as llama.cpp does). **Round 101: done** (Float16 caches by a bound from the weights; B = 32 574 → 1,175).
3. **Host time between the GPU's work** (every model). Prefill: 35% of a Q4_K_M 4,096-token prefill is the GPU waiting (550 ms: 90
   synchronisations and 11,080 kernel launches outside CUDA graphs, about 69 ms of host time per 512-token chunk). Batched decode: 20% of a
   B = 16 Q4_K_M step (2.5 ms: the Generator coalescing 16 fibers' calls). llama.cpp: 3% and 7%. Fix direction: chunks enqueued without a
   synchronisation each, a prefill graph launched as one, the coalescing done once per step. **Round 101: in part** (of the 69 ms a chunk,
   63 were the host lookup of the embedding rows on one thread, now 7; the last prompt token no longer runs alone; B = 16's 2 ms remain).
4. **Extra copies and casts in prefill** (GGUF models): 181 ms of copies and casts (18% of the GPU's busy time; cpy_f32_q alone 136 ms,
   Float32 rows quantised for a cache or a staged operand) where llama.cpp has under 30 ms. And 1.65x llama.cpp's kernels per prefill.
5. **The 4-bit AWQ product at 8 to 32 rows** (any AutoAWQ checkpoint). Skein has 55 to 65% of vLLM's decode at B = 8 to 16 and 40 to 45%
   at B = 32: the own product runs 16 rows a pass (STATUS), and the Q4_1 conversion's ggml MMQ takes over only from 128 rows.
   Not profiled this round (the vLLM traces above); the table is the measurement.
6. **Non-deterministic sums in the own Q4_K product** (any Q4_K file): run-to-run logits up to 0.5 apart; ordered sums cost 11 to 19% at
   B = 8 to 16. Fix direction: an ordered reduction that does not serialise (per-slice partial sums into a workspace, then one reduction).
   **Round 101: in part** (8.5% and 9.6%; atomic stays the default).
7. **More kernels per decode token** (every model): 732 against 614 at B = 1 Q4_K_M (+19%), 746 against 421 BF16 (copies and casts, 409
   of them); in CUDA graphs these cost 3 to 5% (idle 8% against 5%).
8. **AutoAWQ zero points rounded** (numerics, not speed): Q4_1's m = -z s in Float16 plus Q8_1 activations put Mistral-7B AWQ one near-tie
   outside the contract. An exact zero point (Q4_0 plus a correction, or an int4 product with exact zero points) removes it.

What is level already: single-sequence decode of every format (B = 1 within 4% of the best, the weights' bandwidth), Q4_K_M decode at every
B, and attention (flash attention, the same kernels).

## Known gaps and not supported

- Not supported, refused now where they were ignored: rotary scaling types other than default, linear and llama3 (yarn, dynamic, longrope).
- No model class for Phi-4-mini (`phi3` with a partial rotary dimension), OLMoE, gpt-oss, Mixtral, or Gemma 3 safetensors.
- GGUF q4_0, q4_1, q5_x, q2_k and q3_k weights under `auto` are made dense (CausalLM::act()'s list of block formats is narrow).
- ggml-vulkan's flash attention over BFloat16 caches is 2.2e-2 from the reference at a sequence's start, cut or whole (numerics).
- The Q4_K own product's atomic sums (above).
- (round 101) Llama-3.1-8B Q4_K_M is outside the greedy contract against llama.cpp on two of the long-prompt set's prompts, before round 101
  too: round 102 found them near-ties where llama.cpp's own batched Q4_K products (0.5% from float64, Skein's 0.15%) move its gaps (above). AutoAWQ Mistral-7B and Qwen3-8B outside once each (the zero
  points' rounding, mechanism 8); Llama-3.1-8B BF16 once on the long prompts (provisionally BF16 numerics).
- (round 101) 16-bit activations between operations: measured on SDXL at 8 to 11% (the norms and elementwise kernels, about 20% of its
  kernel time, half of it recoverable); the rest of the diffusion gap is the convolutions and products against cuDNN and cuBLAS.
