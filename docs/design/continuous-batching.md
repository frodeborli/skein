# Continuous batching: what compute() does, and what moves into it

Status: proposal for Frode's review (2026-12-20). Nothing in "Changes" is built yet.

## Principle (Frode, 2026-12-17)

Userspace never decides whether concurrent calls wait or run together; Skein does, inside compute(). Batching of diffusion steps, LLM
decode, encoders, anything, should fall out of the design, not from per-model support. "->compute() is where the magic happens, not
outside of it."

## What already holds

- **Coalescing is in sk_run.** Concurrent calls of a graph whose rows are independent along its `batch` axis (core/src/batch.cpp checks
  it) are merged into one pass: the first call starts, calls arriving meanwhile queue, and when the device is free they run as one
  composed graph (inputs concatenated along the batch axis, outputs sliced back per call). core/src/run.cpp:795. Default on: batching
  'dynamic' (core/src/graph.cpp:877); 'off' per graph or project. Limits: max_batch (rows), max_batch_tokens (tokens), per stage.
- **Fibers** coalesce when the async hook is installed (Skein\setup_async()): a call parks its fiber on the job's stream instead of
  blocking the thread. Without fibers calls simply run one after another; there is nothing to batch.
- **Diffusion already batches.** StableDiffusion's UNet step takes t, alphas, guidance and latents as per-row inputs
  (bindings/php/skein-std/src/models/StableDiffusion.php:63-84); rows at different steps, prompts and guidance share a pass
  (StableDiffusionTest checks the batching counts).
- **Shared state** (KV caches, recurrent states) is a slot pool: rows write their own slots (set_rows, attention_kv with slots); the
  composed graph writes the pool once.
- Power-of-two padding of 1-row decode passes keeps the plan count bounded (run.cpp:1106).

## What is outside compute() today, and where it goes

1. **Slot assignment** (Generator::acquireSlots): which pool slot a sequence owns. This is model state ownership (a sequence's history),
   not scheduling; it stays in the model layer. A generic "slot pool" helper in skein-std could serve any stateful model, not only LLMs.
2. **Prompt pieces sized by a pause target** (Generator::pieceForPause, option pauseMs, merged 2026-12-17). The tokens of one sequence's
   prompt are not independent rows, so only the model can split a prompt into pieces. But the *policy* is the batcher's: it already
   measures pass_ms per token bucket. Change: `pause_ms` becomes a graph/project setting like max_batch_tokens, and the batcher answers
   "the largest token count whose measured pass fits the pause target while other callers are mid-sequence" (sk_graph_batch_hint or a
   field in the batching stats). The Generator asks instead of computing; any chunked model (long audio, video frames) asks the same.
3. **Pre-warm** (Generator::prewarm): compiling the plans of the sizes a graph will see, in idle time. The batcher knows the sizes (its
   buckets: powers of two up to max_batch, multiples of 64 up to the token cap) and has seen a real call's inputs, so it can compose and
   compile those plans itself in idle time, yielding to any real call: no app wiring, every model. Prompt-length plans of an LLM stay
   a model hint (the model names the token sizes it will use).
4. **The VAE decoder** has a fixed batch of 1 (StableDiffusion::vaeGraph): image decodes queue instead of batching. Change: a `batch`
   axis like the UNet's.
5. **SkeinApp serializes diffusion calls** in its own code. Once 2 and 4 are in, it can drop that and just call from fibers. (Issue on
   skeinapp.)

## Megakernels

Not in this repo (SkeinApp's qwen3.8 kernels only). When generated decode megakernels arrive they are plans like any other: compiled per
batch bucket, so coalescing keeps working; a bucket the megakernel doesn't cover falls back to the generic plan.

## Order

2 (pause_ms in the batcher) and 4 (VAE batch axis) are small and independent; 3 (batcher pre-warm) after 2; then 5.
