# What keeps Skein from running a future model: a measured survey

Date: 2026-11-30, from main at b4ec0fc (branch `compat`). Question (Frode): which things that Skein does not have keep it from running some
future AI model? Answered by building 26 recent architectures (plus 9 longer-sequence variants) with tiny dimensions and random weights,
exporting them to ONNX, importing them with libskein's importer and running them on the reference backend and on ggml-cpu against
torch's outputs, and by trying the other routes (model_type builders, recipes, tokenizers). The harness is `tools/compat/` and is a gate
(below).

## How it was measured

- `tools/compat/export.py` builds each architecture from its transformers or diffusers configuration class with tiny dimensions (seed 0,
  no download; RWKV-7, which transformers does not have, is a plain-torch reference written from the paper), runs torch, exports
  `model.onnx` (static shapes) and, for the sequence models, `model_dyn.onnx` (the length symbolic), and writes torch's outputs at the traced
  length and at a second length (13 tokens: a graph that kept the traced length fails there). Exporter: torch.onnx dynamo (opset 21) first, the
  legacy TorchScript exporter when dynamo fails. ONNX Runtime runs every export too, to tell exporter problems from Skein's.
- `tools/compat/run.php` imports with `Skein\onnx\load()`, runs on `new Project(backend: 'reference')` (tolerance 1e-4 of the largest output)
  and `new Project('ggml:ggml-cpu:0')` (2e-3); when ggml declines a part, again on `'ggml:ggml-cpu:0, reference:cpu'` (the planner places the
  declined parts on the reference backend: `ref:` in the table). It tries `Skein\models\load()` on the saved checkpoint (the model_type
  route) and `Skein\tokenizers\load()` on the real tokenizer.json of each family (13 public files, a few MB each) against Hugging Face
  tokenizers' ids for 8 texts.
- CPU only: NUMA node 1 of a Xeon E5-2697 v3 (14 cores), `numactl --cpunodebind=1 --membind=1`, under a 40 GB memory cap; torch with 14
  threads. Versions: `tools/compat/requirements.txt` (torch 2.15.0+cpu, transformers 5.24.1, diffusers 0.43.0, onnx 1.23.2, onnxscript 0.7.2).
- Run it: `PYTHON=<venv>/bin/python NUMA="numactl --cpunodebind=1 --membind=1" tools/compat/run.sh <build dir> <out dir> [arch ...]`.
  `EXPORT=0` reuses the exports; `<arch>@<n>` (e.g. `rwkv7@256`) exports and runs an architecture over n tokens (the scaling rows). It exits 1 when a check that `tools/compat/expect.json` records as passing does not pass (169 of 229
  checks pass today; the others are the gaps below).

### Exporter workarounds (not Skein gaps, recorded so nobody hunts them again)

| model | the exporters' problem | what export.py does |
|---|---|---|
| every MoE (DeepSeek-V3, Llama 4, gpt-oss, Qwen3-Next) | transformers 5's default experts call a custom op (`grouped_mm`) that no exporter knows; `eager` experts loop over the experts that got tokens (a data-dependent shape) | `_experts_implementation = "batched_mm"`: each token's experts' weights gathered (static shapes) |
| Llama 4 | RoPE written with complex tensors (`torch.polar`, `view_as_complex`); ONNX has no complex type | the same rotation in real arithmetic |
| Gemma 3n | the activation-sparsity cutoff is `Normal.icdf()` of a constant: argument validation (`_is_all_true`) and `erfinv` do not export (the legacy exporter segfaults) | the quantile as a Python constant |
| Mimi | the convolution padding arithmetic lives in 0-d int64 buffers, which torch.export treats as data | Python ints |
| Qwen2.5-VL, its vision tower | dynamo: data-dependent guards (`get_rope_index`, `cu_seqlens`) | the legacy exporter (succeeds) |
| Mamba2, Falcon-H1, Nemotron-H, RWKV-7 dynamic exports | the traced length is baked in: the chunk padding branch (8 is a multiple of the chunk) or the unrolled per-token loop | none: they fail at 13 tokens in ONNX Runtime too, so the "13" column counts them as exporter failures |

## Per architecture

ONNX columns: pass(max relative error) or the blocker. `+13`: the dynamic graph also agrees at 13 tokens. ms: one run after a warm-up
(ggml-cpu; torch on the same 14 cores). Before/after: the first Skein blocker at the start of the survey, and what blocks now.

| arch | modality | ONNX reference | ONNX ggml-cpu | dynamic length (ref / ggml) | ms ggml / torch | model_type | tokenizer | first blocker at the start | blocks now |
|---|---|---|---|---|---|---|---|---|---|
| llama (control) | text LLM | pass 3.6e-7 | pass 4.2e-7 | pass+13 / ref fallback | 1.6 / 2.8 | **pass** (0.96 ms) | BPE: pass | (dynamic) GatherND | ggml: unknown dims in dynamic graphs |
| qwen3_5 | hybrid LLM (Gated DeltaNet) | pass | pass | pass+13 / placement bug | **163 / 10** (compile 8.9 s) | **pass** 1.1e-3 (0.74 ms) | BPE: pass | depthwise Conv > 64 groups, ScatterElements | ONNX route: perf cliff (chunked delta rule unrolled) |
| deepseek_v3 | MoE LLM, MLA | pass | pass | pass+13 / placement bug | 3.7 / 4.6; T=256: 28 / 9.7 | no builder | BPE: pass | ScatterElements (after the MoE export workaround) | no builder; MLA latent cache; MoE as gathered weights |
| llama4 | MoE LLM, chunked attention | pass | pass | pass+13 / placement bug | 5.5 / 6.9 | no builder | BPE: pass | ScatterElements | no builder; chunked-attention cache |
| gpt_oss | MoE LLM, sinks, sliding | pass | pass | pass+13 / **pass** | 2.8 / 3.9 | no builder | o200k BPE: pass | OneHot (legacy export) | no builder; sinks, sliding cache |
| qwen3_next | hybrid MoE LLM | pass | pass | pass+13 / placement bug | **143 / 10** (compile 11.4 s) | no builder | BPE: pass | ScatterElements | no builder (qwen3_5's layers + MoE); ONNX perf cliff |
| gemma3 | LLM, sliding + global | pass | pass | pass+13 / ref fallback | 9.2 / 8.7 | GGUF only | SentencePiece BPE byte fallback: **blocked** | (dynamic) GatherND | safetensors builder; tokenizer |
| gemma3n | LLM, AltUp, LAuReL, per-layer embeddings, KV sharing | pass | pass | pass+13 / placement bug | 22 / 11 (compile 0.44 s) | no builder | byte fallback: **blocked** | (export only) | no builder; KV sharing; tokenizer |
| lfm2 | hybrid LLM (short conv) | pass | pass | pass+13 / ref fallback | 3.4 / 4.9 | no builder | BPE: pass | (dynamic) Conv of unknown length | no builder; conv-state cache |
| mamba2 | SSM | pass | pass | exporter bakes length / placement bug | 2.7 / 4.6; T=256: 23 / 6.8 | no builder | BPE: pass | depthwise Conv > 64 groups | no builder; SSM + conv state |
| falcon_h1 | hybrid SSM | pass | pass | exporter bakes length / ref fallback | 2.4 / 6.6 | no builder | BPE | depthwise Conv > 64 groups | no builder |
| nemotron_h | hybrid SSM | pass | pass | exporter bakes length / ref fallback | 2.7 / 3.9 | no builder | BPE | depthwise Conv > 64 groups | no builder |
| rwkv7 | RNN (generalised delta rule) | pass | pass | loop unrolled by the exporter | 1.7 / 5.2; T=256: 33 / 75 (compile 0.49 s) | no builder | RWKV trie (no tokenizer.json) | Pad with negative widths, then GroupNormalization | no recurrence primitive; graph grows with T |
| bert | encoder | pass | pass | pass / **pass** | 0.6 / 1.9 | no builder | WordPiece: **blocked** | GatherND | encoder API; tokenizer |
| modernbert | encoder, local + global | pass | pass | pass / **pass** | 1.0 / 2.5 | no builder | BPE: pass | GatherND | encoder API |
| t5 | encoder-decoder | pass | pass | pass / ref fallback | 3.6 / 6.0 | no builder | Unigram: **blocked** | (dynamic) ints beyond 2^24 on ggml | seq2seq generation; tokenizer |
| whisper | speech encoder-decoder | pass | pass | pass / placement bug | 1.0 / 4.2 | no builder | BPE: pass | (dynamic) GatherND | seq2seq generation; log-mel front end (composable: fft exists) |
| mimi | audio codec | pass | pass | - | 7.9 / 8.0 | no builder | - | Pad reflect, then ConvTranspose | streaming conv state |
| siglip | vision encoder | pass | pass | - | 1.4 / 2.9 | no builder | Unigram: **blocked** | - | image preprocessing; encoder API |
| qwen2_5_vl_vision | vision tower | pass | ref fallback (5-D concat) | - | 5.7 / 4.2 | no builder | - | - | ggml 4-D limit |
| qwen2_5_vl_text | VLM text part, M-RoPE (positions given) | pass | pass | - | 1.6 / 2.8 | no builder | BPE: pass | - | no builder |
| qwen2_5_vl | VLM, whole | **blocked: NonZero** | blocked | - | - | no builder | BPE + chat template | NonZero | data-dependent shapes |
| flux | MMDiT | pass 2.2e-6 | ref fallback (Float64) | - | 18 / 5.8 | - | T5 Unigram + CLIP | - | Float64 on ggml; no pipeline |
| sd3 | MMDiT | pass | pass | - | 1.5 / 6.0 | - | CLIP + T5 | - | no pipeline |
| sd_unet | SD 1.x UNet | pass | pass | - | 6.2 / 10.5 | StableDiffusion class | CLIP (ClipTokenizer) | Resize | - |
| wan_dit | video DiT (Conv3d patchify) | pass | ref fallback (5-D concat) | - | 3.8 / 3.1 | - | UMT5 Unigram | - | ggml 4-D limit |
| wan_vae | video VAE (causal Conv3d) | pass 1.6e-6 | ref fallback (5-D concat) | - | **165 / 23** (compile 1.0 s) | - | - | GatherND | ggml 4-D limit: 7x slower |

Tokenizers (13 families): byte-level BPE passes 8/8 texts for all 8 such files (GPT-2, Qwen2, DeepSeek-V3, o200k, Llama 4, OLMo, LFM2,
GPT-NeoX). Blocked: WordPiece (BERT), Unigram (T5, SigLIP), SentencePiece BPE with byte fallback in tokenizer.json (Gemma 3; the GGUF path has
it), CLIP's `Replace` normalizer through `tokenizers\load()` (`ClipTokenizer` exists for Stable Diffusion). No chat templates anywhere.

Scaling (static exports at 64 and 256 tokens, ggml-cpu ms / torch ms): llama 3.6/3.2 and 9.0/4.5 (the builder: 1.95 and 7.7);
deepseek_v3 7.2/5.4 and 28/9.7; mamba2 6.1/4.7 and 23/6.8; rwkv7 9.5/21 and 33/75 (its torch reference is a Python loop).

## Ranked gaps

Counted over the 26 architectures (the 9 length variants not counted). "Cannot run" means no route gives a usable model; "slow" means it
composes and agrees but costs far more than it should.

### Cannot run

1. **No generation path for a graph Skein did not build: 22 of 26 have no route that generates or serves** (model-level feature / loader
   gap). The ONNX route now computes every architecture but one correctly, as a stateless forward. Only `models\load()`'s builders give
   caches, slots and the Generator, and they cover llama, mistral, qwen2, qwen3, smollm3 and qwen3_5 (gemma3 and qwen3moe from GGUF only); the
   only recipe is qwen3_5. Blocks: deepseek_v3, llama4, gpt_oss, qwen3_next, gemma3 (safetensors), gemma3n, lfm2, mamba2, falcon_h1,
   nemotron_h, rwkv7, t5, whisper, qwen2_5_vl (generation); bert, modernbert, siglip (no encoder / pooled-embedding API); flux, sd3, wan (no
   pipeline); mimi.
   *General fix:* let the Generator drive any Graph that declares its state: inputs and outputs named as caches (`past.N.key` /
   `present.N.key`, conv and recurrent states) plus a small state spec (kind: append-KV, ring of W, latent, conv tail of K-1, recurrent
   matrix), so an ONNX file, a saved Skein model or a recipe becomes a CausalLM. Second half: one parameterised decoder recipe in SkeinLang
   (norm kind and offset, QK norm, partial RoPE and its scalings, sliding/chunked/global pattern, sinks, MLP kinds, MoE router kinds,
   shared expert) dispatched by model_type, instead of a PHP class per family. Most of the 14 generative architectures here differ from
   Llama in switches of that kind rather than in new operations; the exceptions are the recurrent ones (gap 5) and the encoder-decoders.

2. **Cache kinds attention_kv does not have** (model-level feature; blocks a builder or recipe for 9). MLA's latent cache (deepseek_v3;
   absorbing W_UK/W_UV so the cache holds the 512-wide latent, not heads); attention sinks (gpt_oss: a learned per-head logit in the
   softmax); chunked local attention (llama4: position p sees its 8192-token chunk); KV sharing across layers (gemma3n); a ring cache for
   sliding windows (attention_kv has the window mask but caches MAX positions: gemma3, gemma3n, gpt_oss, mimi's transformer); SSM state plus
   conv tail (mamba2, falcon_h1, nemotron_h; qwen3_5's builder has both for the delta rule); the RWKV-7 matrix state; cross-attention
   caches (t5, whisper).
   *General fix:* `attention_kv` grows two attributes and one operand rather than new operations: `sinks` (a per-head logit, an extra
   column of the softmax), `chunk` (a block-diagonal window, beside `window`), and a cache `layout` of "ring" (slot = position mod W);
   MLA as a recipe over attention_kv with value dim != key dim and a latent cache (the decomposition exists: two products around it).

3. **Tokenizers** (model-level; blocks 5 families: bert, t5, siglip, gemma3, gemma3n, and the T5/UMT5 text encoders of flux, sd3 and wan).
   *General fix:* the tokenizer.json interpreter gets the two other model kinds (WordPiece: greedy longest match with `##`; Unigram:
   Viterbi over the scored pieces), byte fallback for BPE (the GGUF SPM path has it already: share it), and the normalizers `Replace`,
   `Prepend`, `Strip`, `BertNormalizer` and the pre-tokenizers `Metaspace`, `BertPreTokenizer`, `WhitespaceSplit`. Chat templates: a
   minimal Jinja subset (loops, conditionals, `raise_exception`) over `chat_template.jinja` is what every chat model needs.

4. **Data-dependent shapes** (graph feature; blocks qwen2_5_vl, and every export that writes boolean indexing: `x[mask]`, `masked_scatter`,
   single-argument `torch.where`, eager MoE dispatch). The importer leaves `NonZero` opaque, and Skein's shapes cannot depend on values.
   *General fix:* bounded dynamic shapes, as XLA does: `nonzero(x, max_count)` gives indices padded to a bound plus the count, and the
   consumers (take, scatter, set_rows) honour the count; `masked_scatter` itself is a cumsum and a take, no dynamic shape needed.

5. **Recurrence written as a loop** (graph feature; rwkv7, and qwen3_5 / qwen3_next through ONNX). The exporters unroll Python loops, so
   an exported RWKV-7 is fixed to the traced length (wrong at 13 tokens) and grows with it (compile 22 ms at 8 tokens, 489 ms at 256);
   Skein has `scan` and `while_loop`, but the importer leaves a `Loop` with scan outputs opaque and nothing emits `Scan`.
   *General fix:* a named **generalised delta rule** (state S, per token S <- S (diag(w) + a b^T) + v k^T, output S q: Gated DeltaNet,
   RWKV-7, KDA and Mamba2's SSD are cases of it) beside `gated_delta_rule`, with its chunked and recurrent forms; and the importer maps ONNX
   `Scan` / `Loop` with scan outputs to `sk_scan`.

### Runs, but slow or only with a fallback

6. **Dynamic shapes on ggml** (graph feature; 14 of the 17 dynamic exports do not run on ggml alone: every decoder LLM but gpt_oss, whisper
   and t5; bert, modernbert and gpt_oss do). ggml refuses with "an unknown dimension" at a slice or full whose bound is shape arithmetic
   over a captured 0-d integer constant (e.g. `add(constant, dim)`): the specialisation evaluates dims and scalar arithmetic but not that
   constant. With the reference fallback, 8 then fail in placement: **bug** "placement: stage N on <device> needs decompositions, but its
   program has no expressions" (deepseek_v3, gemma3n, llama4, mamba2, qwen3_5, qwen3_next, whisper, rwkv7 dynamic graphs). Also t5's
   relative-position buckets: "add of integers not proven within 2^24" on ggml.
   *General fix:* specialisation folds integer shape arithmetic over captured small integer tensors (as it does over SKOP_DIM and
   scalars); fix the placement bug; then every dynamic ONNX decoder runs on ggml.

7. **ggml's four dimensions and Float64** (backend gap; wan_dit, wan_vae, qwen2_5_vl_vision: a 5-D concat (video patches, 3-D RoPE); flux:
   Float64 RoPE frequencies). They run only with the reference fallback: wan_vae 165 ms against torch's 23 (7x, 1 s compile), flux 18 vs
   5.8 (3x).
   *General fix:* in the ggml plugin, a rank reduction before refusing: merge adjacent axes that the operation does not separate (a concat
   along axis 2 of [B, C, T, H, W] is a concat along axis 2 of [B, C, T, H*W]), as it already does for the outermost two; and constant
   Float64 subgraphs folded at import (Flux's RoPE frequencies depend only on position ids, which the importer could fold to Float32 tables
   where the result is cast to Float32 anyway).

8. **The chunked delta rule through ONNX: 220x the builder** (performance cliff). Qwen3.5's ONNX export computes the chunked gated delta
   rule as transformers' reference code: a 63-step triangular solve unrolled per chunk and 192 ScatterElements: 163 ms per call on
   ggml-cpu and 8.9 s to compile, against 0.74 ms for `models\load()` (the `gated_delta_rule` named operation) and 10 ms in torch. Qwen3-Next:
   143 ms, 11.4 s. *Fix:* gap 5's named operation, and the importer recognising `com.microsoft`-style fused nodes for it (as it already does
   GroupQueryAttention) so an ONNX file written with the fused node gets the kernel.

9. **MoE through ONNX gathers whole expert matrices per token** (performance cliff at real sizes). On ggml the exported batched_mm MoE
   becomes GET_ROWS of the weights plus MUL_MAT (SKEIN_GGML_TRACE: 111 GET_ROWS, 37 MUL_MAT, no MUL_MAT_ID), linear in tokens x top-k:
   2.9x torch at 256 tokens here, and at DeepSeek-V3's size 88 MB of weights copied per (token, expert): a 512-token prefill would move
   ~360 GB. Skein's own RoutedExperts reaches MUL_MAT_ID.
   *General fix:* recognise "take(w[E, ...], idx) then a batched product" in the ggml plugin as MUL_MAT_ID whatever its rank layout (or a
   named `gather_matmul(x, w, idx)` that the importer emits for that pattern).

10. **Numerics to look at** (not blocking): the Qwen3.5 builder agrees with transformers to 1.1e-3 of the largest logit on the tiny random
    model, where Llama's builder agrees to 4e-7.

Smaller notes: the reference backend is 10-30x slower than ggml at 256 tokens (by design). The CPU-only ggml build of the plugin warns
about variables used only with CUDA (plugins/ggml/backend.cpp: unused `H`, `W`, `q_hk`, `awq_staged`, `run_key` ...), so tools/build.sh
exits 1 there although everything is built.

## What was fixed along the way

Each is a general ONNX operator mapping or a decomposition, with a case in `bindings/php/tests/onnx/models` (make.py; ONNX Runtime is the
oracle, run on the reference backend, on ggml and through the writer). The existing cases' files are byte-identical.

| commit | what | unblocked |
|---|---|---|
| 3596d05 | GatherND, OneHot, ScatterElements (none: last wins; add, max, min), GroupNormalization (opset 18 and 21), ConvTranspose (any rank, groups, output_padding); Pad with negative widths, computed widths, reflect / edge / wrap; Conv as one product over all groups (depthwise as products and a sum), over an unknown length; a Slice's computed bounds; concat of more than 64 values in levels | bert, modernbert, wan_vae, the MoE exports, gpt_oss (legacy), rwkv7, mamba2, falcon_h1, nemotron_h, qwen3_5, qwen3_next, mimi, every dynamic export |
| 77c438f | Resize and Upsample (nearest, linear; four coordinate modes), InstanceNormalization, Einsum over unknown sizes; set_rows' decomposition with zero rows | sd_unet; dynamic mamba2 family; dynamic qwen3_5 on the reference |
| 0d616b6 | group_norm's decomposition over an unknown length | rwkv7 dynamic |
| da1453a | Pad widths that the graph computes may be negative (they were clamped at 0: a silently wrong length) | rwkv7 dynamic |

Before the fixes 12 of the 26 static exports ran on the reference backend (with the exporter workarounds); after them 25 do, and all 25 on
ggml-cpu (4 with the reference fallback).
