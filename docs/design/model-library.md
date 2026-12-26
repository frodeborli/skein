# The model library as SkeinLang recipes (round 94)

Status: **decided by Frode (2026-11-23)**; the decisions are marked **Decided:**. Nothing here is published yet. Splitting the packages under
the `skein/` Composer vendor is not this round's work.

## What changes

Today the models are PHP classes in `bindings/php/skein-std/src/models/`: `Llama`, `Qwen3_5`, `Gemma3`, `Qwen3Moe` and `StableDiffusion`.
Each class builds its graph out of `Skein\` operations. Python and Node would each need to write those classes again.

Under the plan, a model's graph is a `.skein` recipe. Every binding loads it at run time through libskein, so PHP, Python and Node all
build the same graph from one implementation. Each language keeps two things:

- a thin facade that is **generated** from the recipe's signatures;
- the host work no recipe can do (see "What stays in each language" below).

Round 94 provides the mechanism that lets the host build a recipe into its own graph: `sk_lang_build`, and in PHP
`Skein\lang\build()`. With it, recipes can be trained, fine-tuned and adapted with LoRA by each binding's existing trainer, with no
training code in the language (LANGUAGE.md, "Recipes inside a host's graph").

## Layout

```
models/                         one directory in the repository; one package later (skein/models), the facades generated per language
  blocks/                       pieces whose maths is the same wherever they are used
    attention.skein             grouped-query attention: projections, QK norm (optional by has()), rotary, causal mask, cache write
    mlp.skein                   swiGlu (gated), gelu MLP (plain)
    norm.skein                  rmsNorm with offset (1 + w) and without; layerNorm; groupNorm
    embedding.skein             token embedding, tied head, sinusoidal / learned positions
    resnet.skein                the ResNet block (conv, groupNorm, silu, time embedding added), up / down sampling
    cross_attention.skein       attention of x over a context (UNet transformer block, T5 decoder, Whisper decoder)
    dit.skein                   the DiT block (adaLN-zero modulation)
    deltanet.skein              the gated delta rule layer (causal conv1d + recurrent state): Qwen3.5 today, other hybrids later
    moe.skein                   top-k routed experts
  llm/                          decoders: one file per family whose structure differs
    llama.skein                 Llama 2/3, Mistral, Qwen2, Qwen3, Phi-3 (dense: the same structure; names and config differ)
    qwen3_5.skein               Qwen3.5 / 3.6: hybrid delta-rule + gated attention, MTP head
    gemma3.skein                local/global layers, pre and post norms, scaled embedding
    moe.skein                   Qwen3-MoE, Mixtral (llama.skein's layer with blocks/moe.skein's MLP)
  diffusion/
    unet2d.skein                SD 1.x/2.x UNet
    autoencoder_kl.skein        the VAE encoder and decoder
    dit.skein                   DiT / PixArt-style transformers
    schedulers/                 ddim.skein, euler.skein, dpm_solver.skein: one step each, as maths on tensors (the loop stays in the host)
  text/                         encoders
    bert.skein  t5.skein  clip_text.skein
  vision/
    vit.skein  resnet.skein  segformer.skein
  audio/
    whisper.skein               encoder (log-mel input) + decoder with cross-attention and its caches
  formats/
    gguf.skein                  GGUF names and config keys onto the Hugging Face ones (see "Names" below)
```

**What gets shared and what doesn't.** A block is shared only where its maths really is the same. Values that differ go in as
arguments: eps, theta, head counts, the rotary fraction, whether a q_norm exists (`has(w, key)`). Differences in structure become
separate functions. Gemma's four norms per layer and Qwen3.5's attention output gate are structure, so they stay in those families'
own files. They don't become flags on a shared layer. A "universal decoder" with a dozen booleans is ruled out.

Rule of thumb: add a parameter to a block only if every caller passes it as data, never because one caller wants a different shape of
computation.

Llama, Mistral, Qwen2, Qwen3 and Phi-3 really are one structure; they differ only in names and config. That is why they share
`llm/llama.skein`, just as the PHP `Llama` class covers them today.

**Decided:**
- `models/` at the top of the repository (not `skeinlang/models/`, which holds only qwen3 as an example).
- The domains `blocks llm diffusion text vision audio formats`. Segmentation and classification go under `vision/`; embedding models under
  `text/` and `vision/`.
- MoE is `blocks/moe.skein`, used by a short `llm/moe.skein`.

## The rule for named operations

A model never calls a fused kernel. Where a backend has a fast kernel for a concept (rms_norm, rope, the gated delta rule, attention over a
slot pool, the causal convolution), the concept is a **standard-library function written in SkeinLang** (`skeinlang/std.skein`): its body is
the definition, runs interpreted and on every target, and is the conformance reference. When the program is lowered, the call becomes
libskein's **named operation** of that name (`Interp::named_op`), which a backend claims and runs with its fused kernel (ggml-cuda's
`skein_gdn_slots`, `attn_decode`, `skein_conv_slots`), or libskein substitutes the decomposition. Round 94 added `rmsNorm`'s offset,
`softplus`, `rope`'s partial rotation, `causalConv1d`, `l2Normalize`, `gatedDeltaRule` and `attentionSlots` this way, each with a
conformance case against NumPy. Every library model follows this pattern; a recipe that needs a kernel no std function names gets a new std
function with a definition first, never a host-side special case.

## A recipe's entry points

A model file exports **named functions of its config**. Each returns the function the host builds:

```
// Qwen3.5 / 3.6 (text): ...                                   (the comment above a function is its documentation)
decoder(cfg) => (tokens: i64[b, t], positions: i64[b], slots: i64[b], w, state) => { logits: ..., next: ..., out: { "conv.0": ..., ... } };
forward(cfg) => (tokens: i64[t], w) => { logits: ... };        // training: every position's logits, no caches
states(cfg, cap: int, pool: int, kvDtype, stateDtype) { let s = {}; ...; s }  // one pool per layer: conv.<l>, ssm.<l>, k.<l>, v.<l>
flatDecoder(cfg) => (tokens: i64[o, n], tpos: i64[o, n], positions: i64[s], slots: i64[s], starts: i64[s1], last: i64[s], w, state) => { logits, next, out };
```

`flatDecoder` is optional (compiler 4). It is the flat token batch: every sequence's tokens one after another in one row (`tokens`,
and `tpos`, each token's position), and per sequence its first position, its slot, its last token's index in the row, and `starts`
(`[s + 1]`, where each sequence's tokens begin). It gives the logits of each sequence's last token. The std's `attentionFlat`,
`causalConv1dFlat` and `gatedDeltaRuleFlat` are its layers' calls. The Generator runs prompts and decode steps together through one
graph for every number of tokens. A recipe without it still runs, through `decoder`, with a plan per prompt length; it loads with a
warning that says so. Every recipe in `models/` has one.

`states()` replaces the PHP `stateSpec()`. The host reads the dtypes and shapes of the returned expressions without computing
them, so cache and state shapes are defined once, in the recipe, for every language. Since round 95 it returns one pool per layer by
the layer's index (`conv.<l>`, `k.<l>`: the names of skein-std's classes), built field by field (``let s = {}; s[`k.${l}`] = ...``):
separate tensors a backend updates in place.

The weights `w` and the states `state` are record arguments. With `sk_lang_build` the host gives each field as a tensor or an
expression, so a field can be:
- a mapped checkpoint tensor;
- a dequantising expression (GGUF);
- a Parameter (training);
- `W + B·A·α/r` (LoRA).

The recipe can't tell which one it got.

## The facades and their generator

`tools/gen-facades.php` reads each model file's signatures through `sk_lang_signatures` (round 94; PHP `Skein\lang\signatures()`):
the top-level functions with their names, parameters, declared types and shapes, the returned lambda's parameters and the comment above.
Per model it writes:

| PHP | Python | Node |
|---|---|---|
| `Skein\Llm\Qwen3_5` | `skein.llm.Qwen3_5` | `import { Qwen3_5 } from 'skein/llm'` |
| `Skein\Diffusion\UNet2D` | `skein.diffusion.UNet2D` | `skein/diffusion` |
| `Skein\Text\Bert`, `Skein\Vision\ViT`, `Skein\Audio\Whisper` | likewise | likewise |

Each facade is a class with:
- a constructor or loader from a checkpoint directory or a `.gguf` file;
- one typed method per entry point. Parameter types and docblocks come from the recipe; tensor shapes go in the docblock, as the
  stub generator already writes them for operations.

The method body is one call: build the recipe (`Skein\lang\build`, with the source `skein 1; use "<recipe>" decoder; use "<dir>/config.json" as cfg; decoder(cfg)`: SkeinLang imports functions by name and has no module aliases) with the checkpoint's tensors as `w`.

(Archs round 11) A recipe needs no facade of its own to run: `Skein\Llm\FileRecipe` is the generic one, `Skein\models\RecipeLM` the model over it, and `load()` makes it of a `model.skein` or `recipe:` (STATUS.md, "Models as recipes alone").

The generated files are committed. A test fails when a recipe changes and its facade was not regenerated, as `ops.stub.php` already
has. Only the generator is hand-written. The facades never hold maths; anything a facade would need beyond that one call belongs
in the shared host library (next sections).

The class names keep each model's own capitalisation (`Qwen3_5`, `UNet2D`, `ViT`). The namespaces are the domain directories.

**Decided:**
- The namespaces are `Skein\Llm\...`, `Skein\Diffusion\...` and so on, not `Skein\models\...`. `Skein\models\load()` stays as the loader
  that picks the facade from config.json's `model_type`.
- The large reusable architectures are models in their own right, with facades, so that they compose: `UNet2D`, `AutoencoderKL`, the CLIP
  text encoder, `ViT` and the text encoders. Facades for small blocks (attention, the ResNet block) wait; those are reached through recipes.

## Names: Hugging Face, GGUF and quantised formats

- Recipes read **Hugging Face names** (`model.layers.3.self_attn.q_proj.weight`). That is the naming most checkpoints use, and it is
  the naming the PHP classes read today.
- **GGUF** (`blk.3.attn_q.weight`): `formats/gguf.skein` maps names and config keys onto the Hugging Face ones. LANGUAGE.md
  plans this as a library module ("Format mapping as a library"). It needs the map literals of the future-directions list, which
  don't exist yet.
  - Until they do, the tables move out of `Skein\gguf\Weights` (PHP) into **one JSON file**, `models/formats/gguf.json`: names per
    architecture, config keys, and per-architecture conventions such as `norm_offset` and `linear_value_order`. Every binding reads
    that file, so no table is written three times.
  - The conversions llama.cpp's converter applied (`ssm_a` = -exp(A_log); norms stored as 1 + w) are handled by the recipe:
    `has(w, "...A") ? w["...A"] : -exp(w["...A_log"])`, and `cfg.norm_offset`.
- **Quantised weights** stay out of the recipe's maths:
  - GGUF blocks are given as expressions that dequantise. libskein fuses them with the product that reads them, as the PHP classes
    rely on today.
  - Compressed-tensors 4-bit (AWQ/GPTQ, round 95): the host gives `name.weight_packed` as a UInt4 [n, k] view of the packed integers and
    `name.weight_zero_point` repacked to UInt4 [n, g] (the format's host part, like GGUF's blocks); the recipe's `_lin(x, w, name)` calls
    std's `linear4(x, q, scales, zeros)` when `has(w, name + ".weight_packed")`. Its definition dequantises; lowered with UInt4 operands it
    is libskein's `matmul_nbits` (Skein's own AWQ kernels on ggml-cuda), its activation Q8_1 where the build's numerics say so.

## What stays in each language

Recipes are pure graphs. Each binding keeps, as a small shared library (not per model):

- **I/O:**
  - reading safetensors and GGUF headers and mapping their bytes, or calling libskein's `sk_load`;
  - converting weight dtypes and caching the result (`Weights::converted`);
  - repacking zero points;
  - tokenizers and chat templates (LANGUAGE.md: they are not part of the language).
- **Running:**
  - Project, placement, devices and memory budgets;
  - compiling a built graph once (since round 95 one graph for every size: a recipe built for symbolic dimensions);
  - the async integration (phasync in PHP, asyncio in Python, promises in Node).
- **The decode loop:**
  - feeding tokens, scheduling the slot pool, continuous batching, stopping;
  - choosing the state dtype (the round-93 F16 rule);
  - speculative rounds (MTP). The draft head's graph (`speculative(cfg, k)`) belongs in the recipe; not ported yet (STATUS round 95).

  The loop runs the recipe's decoder graph many times; the graph itself is the recipe's.
- **The sampler loop:** temperature, top-k/top-p, repetition penalties, and grammar constraints that read host data. The recipe can
  return top-k values and indices, as the PHP decoder's `sampleK` does today.
- **Diffusion schedules:** the scheduler step is a recipe; the loop over steps and classifier-free guidance batching stay in the host.

The PHP `Generator` and `Sampler` are this host library already. Since round 95 a model runs its batch decoder from its recipe with
`$model->withRecipe()` (`CausalLM`: the facade of the class's name, `Skein\Llm\Qwen3_5`): the recipe is built once for run-time sizes
(`'batch'`, `'seq'`; LANGUAGE.md, "Run-time sizes") and the Generator runs it unchanged, prefill chunks, slots and dynamic batching
included (STATUS round 95).

## Order of work (proposed)

1. Qwen3.5 as a recipe, gated token for token against the PHP class (round 94). This shows the decoder interface, the facade and the
   host library together.
2. `blocks/` drawn out of the Qwen3.5 recipe and `llm/llama.skein`; Llama, Qwen3 and Gemma 3 move over, each gated against its PHP class.
3. The facade generator for PHP, then Python and Node, from the same signatures.
4. Diffusion, text, vision and audio; after that, the PHP model classes are removed.
5. The package split under `skein/`.
