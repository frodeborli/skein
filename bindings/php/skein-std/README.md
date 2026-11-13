# skein-std

Building blocks for designing neural networks **by hand** in PHP, on top of libskein's PHP extension (`../`, namespace `Skein\`) and
[ext-buffers](../../../../ext-buffers) (beside libskein) (`Buffers\`: tensors and dtypes), with any of libskein's backends underneath (reference,
onnxruntime, ggml, pjrt, iree). Package `frodeborli/skein-std`.

The goal is not "run this model". It is that the library has what it takes for you to write the model yourself: every layer in `src/models/` is ordinary PHP over the
primitives (`matmul`, `where`, `sum`, `take`, ...), and loading a checkpoint is only a consumer that proves the building blocks are complete. What had to exist, and why it is
a composite and not a new primitive, is in [docs/feature-ledger.md](docs/feature-ledger.md).

```php
$model = Skein\models\load('/models/Qwen3.5-0.8B', Buffers\DType::Float32);     // config.json + safetensors (sharded or not), text only
$tok   = Skein\tokenizers\load('/models/Qwen3.5-0.8B');
$gen   = new Skein\models\Generator($model, maxLen: 2048);                       // owns the caches; one fixed-shape graph for every token
foreach ($gen->generate($tok->encode($prompt), 100, ['temperature' => 0.7, 'top_p' => 0.9]) as $id) {
    echo $tok->decode([$id]);
}
```

`php examples/generate.php <model-dir> "prompt" [--dtype=float16 --cuda --graph --embed-on-host --tokens=N --temperature=T --chat]`.

## What is in it

| | |
|---|---|
| `src/functions.php` | building blocks over the primitives and the named operations of the extension (`rms_norm`, `layer_norm`, `silu`, `gelu`, `softplus`, `softmax`, `rope`, `attention`, `attention_kv`, `gated_delta_rule`, `causal_conv1d`, `matmul_nbits` are its functions): `l2_normalize`, `softmax`, `log_softmax`, `argmax`, `mean`, `abs`, `min`, `rsqrt`, `repeat_interleave`, `rope_inv_freq` / `rope_cos_sin` (the tables of `rope()`), `add_rms_norm`, `cache_set`, `cache_set_chunk`, `iota`, `tril_mask` |
| `src/quantized.php` | the loaders of 4-bit weights for `matmul_nbits()` (a named operation: MatMulNBits on onnxruntime, dequantise-and-multiply elsewhere), `dequantize_nbits()`, `repack_zero_points()` |
| `Skein\safetensors\` | wrappers of libskein's `Skein\load()` / `save()`: `open()` (a `Weights` object: mapped read-only tensors, sharded index, metadata, single rows, converted copies, quantised layouts by name), `load()` (a Graph with outputs and no inputs), `save()` |
| `Skein\data\` | documents as arrays (reading files is the caller's: plain PHP, or charm/jsonl, charm/csv, charm/parquet), `split()`, `Tokens`, `Loader` (packing with document boundaries, a seeded order, fixed shapes, a resumable position), `Prefetch` (the next batch made while the device computes). `examples/finetune_lora.php`: Llama 3.2 1B + LoRA on dolly-15k with validation, checkpoints and resume, exported to GGUF |
| `Skein\gguf\` | `Weights` (a GGUF file's tensors under Hugging Face names, its configuration and tokenizer), `save()` (a GGUF writer), `export()` (Llama, Qwen2, Qwen3 as llama.cpp's converter and llama-quantize write them: BF16/F16/F32, Q8_0, Q4_K) |
| `Skein\tokenizers\` | `load()`: byte-level BPE from `tokenizer.json` (regex Split, Digits, ByteLevel, NFC/NFD/NFKC/NFKD/Lowercase, added tokens, template post-processing); checked against Hugging Face `tokenizers` on 2 corpora |
| `Skein\models\` | `llama()` (Llama, SmolLM2, Mistral, Qwen2/3 ...), `qwen3_5()` (hybrid gated delta-rule + gated GQA), `load($dir)` (dispatch on `model_type`), `Quantized` (compressed-tensors int4), `Generator` (state, `computeInto`, CUDA graphs, ping-pong state), `Sampler` |
| `Skein\nn\` | layers as plain functions (PyTorch's layouts): `linear`, `embedding`, `dropout`, `conv1d`, `conv2d`, `mlp`, `transformer_block`; `Skein\nn\init\`: PyTorch's initialisation formulas (xavier, kaiming, nn.Linear's) from Philox numbers |
| `Skein\train\` | `Parameters`, `Lora`, the optimizers `SGD`, `Adam`, `AdamW`, `Lion`, `Adafactor` (hyperparameters are run inputs; global-norm clipping; gradient accumulation), `Schedule`, `Rng` (Philox seed and offset as graph inputs), `Checkpoint` (save and resume as safetensors). Checked against PyTorch: tests/ToolkitTest.php |

A model is a recipe: `$model->decoder($maxLen)` returns **one** Graph over `T` tokens (`tokens` of shape `[seq]`, `T` symbolic and bounded by `$maxLen`) with the
key/value caches and recurrent states as inputs and their new values as outputs (`out.<state>`), plus the `logits` of the last token and the greedy `next`. Prompt
processing and decoding run the same graph: a backend that compiles per shape (pjrt, onnxruntime, ggml) keeps one plan per `T` it sees, and the plans share one copy of
the weights. `Generator` feeds a prompt in chunks (option `prefillChunk`, 512 by default, halved when a chunk does not fit; on pjrt, IREE and CUDA graphs the remainder
goes as powers of two, so the number of plans stays small) and decodes with `T = 1`.

### Memory, start-up and the cache directory

`Weights::converted()` (a weight in the compute dtype) and the repacked zero points are computed once per checkpoint and kept as files in `SKEIN_STD_CACHE_DIR` (default `~/.cache/skein-std`; from 4 KB up; keyed by the checkpoint file's path, size and
modification time, the tensor and the conversion) and mapped read-only from there: they are page cache, not anonymous memory (a 27B model: 11 GB less anonymous memory, and a second process does not convert or repack again). `Generator` passes
`session_dir` (`sessions/` there) to the onnxruntime backend, so the weights are mapped files all the way to the device (see ext-buffers-onnx). `Generator` option `sampleK` keeps the top-K selection on the device. The key/value caches are updated in place
(`attention_kv`, `CausalLM::inPlaceStates()`).

## Verified

All numbers measured on this machine (2 x 14 core Xeon E5-2697v3, RTX 3090, ONNX Runtime 1.31.1).

| Model | Check | Result |
|---|---|---|
| tiny Llama and tiny Qwen3.5 (random weights, `tests/data`, made by transformers) | logits of an 11 token sequence, every greedy token | match transformers within 2e-4 on the reference and onnxruntime backends (run in the test suite) |
| SmolLM2-135M from its `model.safetensors` | 50 greedy tokens vs transformers | identical |
| Qwen3.5-0.8B (bf16 checkpoint, computed in Float32) | logits at the last prompt token, 4 prompts | max abs difference 1.4e-5 to 3.5e-5 (logits up to 30); 50 greedy tokens identical for all 4 prompts (onnxruntime); first tokens identical on the reference backend |
| Qwen3.8-27B AWQ-INT4 (compressed-tensors, group 32), first 4 layers | logits vs transformers on dequantised weights | 1.8e-5 (CPU, Float32, MatMulNBits), 9.6e-3 (GPU, Float16) |
| Qwen3.8-27B AWQ-INT4, all 64 layers, RTX 3090 | 40 greedy tokens x 3 prompts vs vLLM 0.26 (same checkpoint, float16) | **identical** |

Speed and memory of the 27B on the 3090 (Float16, onnxruntime CUDA, CUDA graph replay, the embedding table on the host, one prompt at a time; the machine is shared, so speeds vary from run to run):

| context (static cache) | GPU memory | decode |
|---|---|---|
| 512 | 18.4 GB | 16 to 26 tokens/s (best 26.4, typically 18) |
| 4096 | 18.8 GB | 19.8 tokens/s |
| 16384 | 23.4 GB | 9.7 tokens/s (every step rewrites the whole cache and attends over all of it) |
| 32768 | does not fit | |

Host: the 20 GB of weights are mapped (page cache, shared), 19 GB resident after the upload, 32 GB peak while uploading.

Round 6 (the embedding table in the graph, `sampleK` 8, RMSNorm as one kernel): **31.5 tokens/s** at 512 and at 4096 tokens of context, 20.3 GB of GPU memory; a step is 33 ms with
5,100 kernels (the 4-bit matrix products 58%, elementwise 15%, the output head and dense products 11%, norms and reductions 9%). First token: 47 s warm (35 s of it is ONNX
Runtime optimising the graph), 58 s with a cold page cache (the weight files are read ahead), the first time for a checkpoint a few minutes more (the converted weights and
the repacked zero points are written to the cache directory, and the session directory is made). `SKEIN_TIMING=1` prints where the time goes.

### Speculative decoding (`Generator` option `mtp`)

Qwen3.5 checkpoints carry a multi-token-prediction layer (`mtp.*`). `new Generator($model, $maxLen, [..., 'mtp' => $k])` drafts $k tokens with it and verifies them in one pass
of the model over $k + 1 positions (one graph per round, `Qwen3_5::speculative()`, replayed from a CUDA graph), greedy only. On the 27B (3090, 512 or 4096 tokens of context):

| k | tokens/s | drafts accepted | tokens per round |
|---|---|---|---|
| 0 (plain greedy) | 31.4 | | 1 |
| 1 | 40.7 | 87% | 1.87 |
| 2 | 51.6 | 80% | 2.60 |
| **3** | **56.0** | 70% | 3.08 |
| 4 | 49.8 | 64% | 3.56 |

**Identity**: the tokens are those of plain greedy decoding except at fp16 ties: where the two highest logits are within two steps of Float16 at that size, the batched
verification (other matrix kernels than the single-token step, which sum in another order) may round the other way and pick the other token. On the 27B the first
such place in the test prompt is token 134 (the two logits 0.0156 apart, one Float16 step); everything before it is identical for every k, and k = 4 was identical over all
256 tokens. `Skein\models\greedy_agrees()` compares two runs this way (tests/ModelsTest.php uses it, with Qwen3.5-0.8B: identical for k = 1..3). The same holds for a model split
across backends by the placement: SmolLM2 over onnxruntime CUDA and IREE CPU differs from transformers at one token of one prompt, where float32 transformers has the two
logits 0.020 apart.

## Not done, and why

See the ledger. In short: sampling beyond argmax runs in PHP; no MoE; only compressed-tensors int4 (not AutoAWQ's or GPTQ's layouts); no vision; the prompt goes through the step
graph one token at a time unless `prefillChunk` is set (chunked prefill is a second graph and so a second set of weights on a GPU).

## Tests

`tests/run.sh` (needs the three extensions built; `EXT_DIR`), with `SMOL_DIR` and `QWEN35_DIR` for the tests that use real models. `tests/tools/make_tiny_models.py` regenerates the
transformers reference data.
