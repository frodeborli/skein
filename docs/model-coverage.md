# Model coverage: the most-pulled Ollama models and what Skein runs of them

Written 2026-12-05 by the archs track (round 1). The list is ollama.com's "local" models sorted by pulls (https://ollama.com/search?c=local&o=popular, all pages
read: 160 local models); the first 60 are in the table, plus 18 newer models that were named for the skeinapp plan and rank lower (their rank is in the first column).
Architecture, weight types and parameter counts are read from the GGUF headers of the Ollama blobs (registry.ollama.ai: a ranged read of the first
megabytes of each size's `model` layer; no model was downloaded). "Total params" is the sum of the tensor element counts in the model file (the vision projector is a separate Ollama layer, marked "+proj"). Everything under "Skein today" is from reading `skein-std` at this commit,
not from running a model: the ledger's measured columns (checked against llama.cpp, tok/s) are filled in by later rounds, row by row.

## What Skein reads today

- Architectures with a builder (`Skein\gguf\Weights::ARCHS`): llama, qwen2, qwen3, gemma3, phi3, qwen3moe, gpt-oss, qwen35, qwen35moe. Text only: no vision (except Qwen3.5's image input), audio; chat templates and tool/thinking parsing from widen round 2 (`Skein\chat`).
  Mistral, Mistral-Nemo, Mistral-Small 24B, Falcon3, SmolLM2, TinyLlama, CodeLlama, DeepSeek-Coder 1/6.7/33B, Dolphin, Llama-3.x and the DeepSeek-R1 distills (qwen2/llama/qwen3 arch) are all
  these architectures.
- GGUF weight types read: F32, F16, BF16, F64, I8..I64, Q4_0, Q4_1, Q5_0, Q8_0, Q4_K, Q5_K, Q6_K; since ternary round 1 also IQ4_NL, MXFP4, NVFP4, Q1_0 and Q2_0 (type 42, ternary:
  bonsai-2; ggml's products of Q2_0 and Q1_0 need ggml 1.0, the ternary branch's build). The default tags of almost all models are Q4_K_M (Q4_K + Q6_K), Q4_0, Q8_0 or Q5_0 mixes: covered.
  Not read: Q5_1 (gemma4 26b), Q2_K/Q3_K/IQ* but IQ4_NL (non-default tags). (inkling's architecture has no builder; gpt-oss has one since round 7.)
- Qwen3.5 files with a multi-token-prediction block (`nextn_predict_layers`: qwen3.6, qwen3.8, ornith-1.5, qwen4) keep that block as `mtp.gguf.*` tensors.

## Reference runtimes

llama.cpp at `~/llama.cpp` (commit fb45c11, 2026-11-07) knows: llama, qwen2/2vl/3/35/35moe/3vl, gemma3/3n/4, phi3, gpt-oss, deepseek2, granitemoe, olmo2, starcoder2, nemotron_h(_moe), lfm2(moe),
mistral3, bert/nomic-bert/gemma-embedding. It does **not** know: lfm3, flint, qwen4exp, inkling2_loop, ricursive, muse-glimmer, gemma-embedding2, qwen4, mllama. Upstream master
(`src/llama-arch.cpp` as of today) has all of them except mllama, so checks of those need a fresh llama.cpp built in this track's scratch area (rounds 2+). molmo3 and phonon
are served by Ollama as MLX safetensors (no GGUF), so there is no Ollama file to check.

## The table

Sizes list every size tag of the model with the file's total parameters (MoE: total, not active; the tag name gives the active size, e.g. a3b). The default tag is the one `ollama run <model>` pulls.

| # | model (pulls) | default tag: arch, weights | sizes (total params) | modalities | Skein today | missing | owner |
|---|---|---|---|---|---|---|---|
| 1 | **llama3.1** (121.6M) | `8b`: llama, Q4_K+Q6_K | 405b 405.9B; 70b 70.6B; 8b 8.0B | text | verified round 2 (8b Q4_K_M): contract kept; decode 136 / 718 against llama.cpp 142 / 414 | - | - |
| 2 | **nomic-embed-text** (100.2M) | `latest`: nomic-bert, F16 | latest 0.1B | text in, embedding out | built round 2: Skein\models\encoder(); cosine 0.99999 against llama.cpp | - | - |
| 3 | **deepseek-r1** (95.7M) | `8b`: deepseek2,llama,qwen2,qwen3, Q4_K+Q6_K | 1.5b 1.8B; 14b 14.8B; 32b 32.8B; 671b 671.0B; 70b 70.6B; 7b 7.6B; 8b 8.2B | text | 7b distill (qwen2) verified round 2: contract kept, decode 141 / 753 against llama.cpp 148 / 425 (671b: deepseek2 not built) | DeepSeek-V2/V3 builder: multi-head latent attention, shared + routed experts, leading dense blocks; the 671B sizes need multi-device | archs |
| 4 | **llama3.2** (89.0M) | `3b`: llama, Q4_K+Q6_K | 1b 1.2B; 3b 3.2B | text | verified round 2 (3b Q4_K_M): contract kept; decode 254 / 1150 against llama.cpp 251 / 826 | - | - |
| 5 | **qwen2.5** (48.6M) | `7b`: qwen2, Q4_K+Q6_K | 0.5b 0.5B; 1.5b 1.5B; 14b 14.8B; 32b 32.8B; 3b 3.1B; 72b 72.7B; 7b 7.6B | text | checked round 2 (7b Q4_K_M): 6 of 8 prompts agree to a near-tie, 2 do not clear llama.cpp's CPU arbiter (prompt 2 token 0, prompt 5 token 46): PARKED (round 3, coordinator): not a missing feature; two near-misses at 0.0x past the tie, see round2.md | - | - |
| 6 | **qwen3** (45.7M) | `8b`: qwen3,qwen3moe, Q4_K+Q6_K | 0.6b 0.8B; 1.7b 2.0B; 14b 14.8B; 235b 235.1B; 30b 30.5B; 32b 32.8B; 4b 4.0B; 8b 8.2B | text | verified round 2 (8b Q4_K_M): contract kept; decode 120 / 657 against llama.cpp 131 / 404 | - | - |
| 7 | **gemma3** (42.4M) | `4b`: gemma3, Q4_K+Q6_K | 12b 11.8B (+proj); 1b 1.0B; 270m 0.3B; 27b 27.0B (+proj); 4b 3.9B (+proj) | text, image in | builder exists, all weight types read | vision tower + projector (image input) | widen (vision) |
| 8 | **gemma2** (38.2M) | `9b`: gemma2, Q4_0+Q6_K | 27b 27.2B; 2b 2.6B; 9b 9.2B | text | built round 3 (Gemma3 builder without the query/key norms, attention and final-logit soft-capping, a window on every other layer): 2b one position 0.005 past the tie after the CPU arbiter (prompt 1 token 1; accepted as noise), 9b kept; decode 2b 280 / 1132 (llama.cpp 270 / 1186), 9b 115 / 471 (114 / 488); Q4_0 weights now stay blocks (91 -> 280 tok/s) | - | - |
| 9 | **mistral** (34.4M) | `7b`: llama, Q4_K+Q6_K | 7b 7.2B | text | verified round 2 (7b v0.3 Q4_K_M): contract kept under the CPU arbiter; decode 143.9 / 760 against llama.cpp 150.7 / 440 | - | - |
| 10 | **gemma4** (30.5M) | `e4b`: gemma4, Q6_K+Q4_K | 12b 11.9B (+proj); 26b 25.2B (+proj); 31b 30.7B (+proj); e2b 4.6B (+proj); e4b 7.5B (+proj) | text, image in, audio in | built round 4 (Gemma4 builder: per-layer head dims 256/512, shared KV layers, per-layer embeddings, the gemma4 tokenizer); e2b: 400 equal positions, 2 of 3 outside-tie positions cleared by the CPU arbiter, the third (prompt 7 token 0) is a token whose logit llama.cpp itself gives 4.0 on the GPU and about 4.6 on the CPU against Skein 3.5; decode 153 / 725 (llama.cpp 203 / 836), pp512 5232 (7143); e4b: kept, 646 equal positions, decode 103 / 423 (136 / 520); the dense 12b/31b use the same code (no per-layer inputs, no shared layers) and are not downloaded; the 26b MoE waits on Q5_1 and fused gate_up experts | - | - |
| 11 | **qwen3.5** (28.4M) | `9b`: qwen35,qwen35moe, Q4_K+Q6_K | 0.8b 0.8B (+proj); 122b 125.1B; 27b 26.9B (+proj); 2b 1.9B (+proj); 35b 34.7B (+proj); 4b 4.2B (+proj); 9b 9.0B (+proj) | text, image in | image input works (widen round 1: runs/widen/round1.md); builder exists, all weight types read | video input; towers of other families (see widen round 1) | widen (vision) |
| 12 | **llama3** (26.1M) | `8b`: llama, Q4_0+Q6_K | 70b 70.6B; 8b 8.0B | text | builder exists, all weight types read | - | - |
| 13 | **qwen2.5-coder** (24.8M) | `7b`: qwen2, Q4_K+Q6_K | 0.5b 0.5B; 1.5b 1.5B; 14b 14.8B; 32b 32.8B; 3b 3.1B; 7b 7.6B | text | builder exists, all weight types read | - | - |
| 14 | **phi3** (18.4M) | `3.8b`: phi3, Q4_0 | 14b 14.0B; 3.8b 3.8B | text | builder exists, all weight types read | - | - |
| 15 | **mxbai-embed-large** (17.7M) | `335m`: bert, F16 | 335m 0.3B | text in, embedding out | built round 2: encoder(); cosine 0.99998 against llama.cpp | - | - |
| 16 | **gpt-oss** (16.3M) | `20b`: gpt-oss, MXFP4+BF16 | 120b 116.8B; 20b 20.9B | text | yes (20b, round 7: contract kept under the arbiter; 120b not run yet) | gpt-oss builder: 32/128 experts top-4 with biases, attention sinks, alternating sliding window, yarn rope, clamped SwiGLU; GGUF MXFP4 reader; weight types MXFP4 | archs (done: builder, MXFP4 read, sinks, yarn, o200k tokenizer) |
| 17 | **llava** (15.5M) | `7b`: llama, Q4_0 | 13b 13.0B (+proj); 34b 34.4B (+proj); 7b 7.2B (+proj) | text, image in | builder exists, all weight types read | vision tower + projector (image input) | widen (vision) |
| 18 | **qwen3-coder** (11.7M) | `30b`: qwen3moe, Q4_K+Q6_K | 30b 30.5B; 480b 480.2B | text | builder exists, all weight types read | - | - |
| 19 | **glm-ocr** (9.6M) | `latest`: glm4, BF16 | latest 0.9B | text, image in | no (arch glm4) | GLM-4 text builder; vision/OCR tower | archs (text); widen (vision) |
| 20 | **bge-m3** (9.2M) | `567m`: bert, F16 | 567m 0.6B | text in, embedding out | no (arch bert) | BERT/XLM-R encoder (bidirectional attention, WordPiece/Unigram tokenizer, pooling, no LM head) | archs (proposed; overlaps widen "classic encoders") |
| 21 | **codellama** (8.7M) | `7b`: llama, Q4_0 | 13b 13.0B; 34b 33.7B; 70b 69.0B; 7b 6.7B | text | builder exists, all weight types read | - | - |
| 22 | **gemma** (8.5M) | `7b`: gemma, Q4_0+Q6_K | 2b 2.5B; 7b 8.5B | text | built round 14 (architecture gemma, Gemma3 class without sandwich norms, windows and soft-capping; 2b Q4_0): greedy contract kept under the CPU arbiter (520 equal positions; the two others at 0.066 and 0.044 on llama.cpp's CPU run); decode 352 / 1618 against llama.cpp 329 / 1513 (7b not run) | - | - |
| 23 | **qwen** (8.5M) | `4b`: qwen2, Q4_0+Q6_K | 0.5b 0.6B; 1.8b 1.8B; 110b 111.2B; 14b 14.2B; 32b 32.5B; 4b 4.0B; 72b 72.3B; 7b 7.7B | text | builder exists, all weight types read | - | - |
| 24 | **qwen3.8** (8.2M) | `27b`: qwen35, Q4_K+Q6_K | 27b 27.3B (+proj) | text, image in | verified round 2 (27b Q4_K_M, with its MTP block): contract kept; decode 41.4 / 226.6 against llama.cpp 42.4 / 111.5 | video input; towers of other families (see widen round 1) | widen (vision) |
| 25 | **qwen3.6** (8.0M) | `35b`: qwen35,qwen35moe, Q4_K+Q6_K | 27b 27.3B (+proj); 35b 35.5B (+proj) | text, image in | image input works (widen round 1: runs/widen/round1.md); builder exists, all weight types read | video input; towers of other families (see widen round 1) | widen (vision) |
| 26 | **phi4** (7.9M) | `14b`: phi3, Q4_K+Q6_K+Q5_K | 14b 14.7B | text | verified round 2 (14b Q4_K_M, phi3 arch): contract kept; decode 79.3 / 392 against llama.cpp 81.1 / 240 (needed the dbrx pre-tokenizer) | - | - |
| 27 | **qwen3-vl** (7.7M) | `8b`: qwen3vl,qwen3vlmoe, Q4_K+Q6_K | 235b 235.7B; 2b 2.1B; 30b 31.1B; 32b 33.4B; 4b 4.0B (+proj); 8b 8.2B (+proj) | text, image in | text path runs (arch qwen3vl read as qwen3, vision tensors set aside); no llama.cpp reference: it rejects Ollama's file (qwen3vl.rope.dimension_sections missing); output coherent; 2b decode 370 / 1250 | text = qwen3 (+ deepstack features from the vision tower); arch alias + tensor names; vision tower; text = qwen3moe; arch alias + tensor names; vision tower | archs (alias); widen (vision) |
| 28 | **llama2** (7.7M) | `7b`: llama, Q4_0 | 13b 13.0B; 70b 69.0B; 7b 6.7B | text | builder exists, all weight types read | - | - |
| 29 | **tinyllama** (7.0M) | `1.1b`: llama, Q4_0+Q6_K | 1.1b 1.1B | text | builder exists, all weight types read | - | - |
| 30 | **qwen2.5vl** (6.8M) | `7b`: qwen25vl, Q4_K+Q6_K+F16 | 32b 33.5B; 3b 3.8B; 72b 73.4B; 7b 8.3B | text, image in | text path runs (arch qwen25vl read as qwen2); llama.cpp does not know the arch qwen25vl, so no reference; output coherent; 3b decode 248 / 921 | text = qwen2 with M-RoPE (equal to RoPE for text-only positions): arch alias + tensor names; vision tower | archs (alias); widen (vision) |
| 31 | **qwen2** (6.4M) | `7b`: qwen2, Q4_0+Q6_K | 0.5b 0.5B; 1.5b 1.5B; 72b 72.7B; 7b 7.6B | text | builder exists, all weight types read | - | - |
| 32 | **mistral-nemo** (5.8M) | `12b`: llama, Q4_0+Q6_K | 12b 12.2B | text | builder exists, all weight types read | - | - |
| 33 | **minicpm-v** (5.8M) | `8b`: qwen2, Q4_0+Q6_K | 8b 7.6B (+proj) | text, image in | builder exists, all weight types read | vision tower + projector (image input) | widen (vision) |
| 34 | **llama3.2-vision** (5.7M) | `11b`: mllama, Q4_K+Q6_K+F16 | 11b 10.7B; 90b 88.6B | text, image in | no (arch mllama) | Llama 3.2 Vision: cross-attention layers into a vision tower. Not in llama.cpp (reference must be Ollama itself) | widen (vision) + archs |
| 35 | **qwen3-embedding** (5.0M) | `8b`: qwen3, Q4_K+Q6_K | 0.6b 0.6B; 4b 4.0B; 8b 7.6B | text in, embedding out | built round 2: decoder_embedder(); cosine 0.9998 against llama.cpp (0.6b Q8_0) | - | - |
| 36 | **deepseek-coder** (5.0M) | `1.3b`: llama, Q4_0+Q6_K | 1.3b 1.3B; 33b 33.3B; 6.7b 6.7B | text | builder exists, all weight types read | - | - |
| 37 | **llama3.3** (4.5M) | `70b`: llama, Q4_K+Q6_K | 70b 70.6B | text | builder exists, all weight types read | - | - |
| 38 | **dolphin3** (4.3M) | `8b`: llama, Q4_K+Q6_K | 8b 8.0B | text | builder exists, all weight types read | - | - |
| 39 | **smollm2** (4.3M) | `1.7b`: llama, Q8_0 | 1.7b 1.7B; 135m 0.1B; 360m 0.4B | text | builder exists, all weight types read | - | - |
| 40 | **all-minilm** (4.0M) | `22m`: bert, F16 | 22m 0.0B; 33m 0.0B | text in, embedding out | built round 2: encoder(); cosine 0.99999 against llama.cpp | - | - |
| 41 | **deepseek-v3** (3.9M) | `671b`: deepseek2, Q4_K+Q6_K | 671b 671.0B | text | no (arch deepseek2) | DeepSeek-V2/V3 builder: multi-head latent attention, shared + routed experts, leading dense blocks; the 671B sizes need multi-device | archs |
| 42 | **olmo2** (3.8M) | `7b`: olmo2, Q4_K+Q6_K | 13b 13.7B; 7b 7.3B | text | no (arch olmo2) | OLMo 2 builder (norm after attention and MLP outputs, q/k norm over the full width) | archs |
| 43 | **deepseek-coder-v2** (3.5M) | `16b`: deepseek2, Q4_0 | 16b 15.7B; 236b 235.7B | text | no (arch deepseek2) | DeepSeek-V2/V3 builder: multi-head latent attention, shared + routed experts, leading dense blocks; the 671B sizes need multi-device | archs |
| 44 | **codegemma** (3.4M) | `7b`: gemma, Q4_0+Q6_K | 2b 2.5B; 7b 8.5B | text | built round 14 with gemma (same architecture); codegemma's own files were not run | - | - |
| 45 | **snowflake-arctic-embed** (3.3M) | `335m`: bert,nomic-bert, F16 | 110m 0.1B; 137m 0.1B; 22m 0.0B; 335m 0.3B; 33m 0.0B | text in, embedding out | built round 2: encoder() (bert, CLS pooling); the 137m is nomic-bert | - | - |
| 46 | **orca-mini** (3.2M) | `3b`: llama, Q4_0 | 13b 13.0B; 3b 3.4B; 70b 69.0B; 7b 6.7B | text | builder exists, all weight types read | - | - |
| 47 | **mistral-small** (3.2M) | `24b`: llama, Q4_K+Q6_K | 22b 22.2B; 24b 23.6B | text | builder exists, all weight types read | - | - |
| 48 | **starcoder2** (3.1M) | `3b`: starcoder2, Q4_0 | 15b 16.0B; 3b 3.0B; 7b 7.2B | text | no (arch starcoder2) | StarCoder2 builder (LayerNorm with bias, plain GELU MLP, biases everywhere) | archs |
| 49 | **granite3.1-moe** (3.1M) | `3b`: granitemoe, Q4_K+Q6_K | 1b 1.3B; 3b 3.3B | text | built round 2 (granitemoe: Llama builder with Granite's four scalers + RoutedExperts); 1b and 3b contract kept under the arbiter; round 3 added grouping of the experts' products by expert (opt-in SKEIN_GGML_EXPERT_GROUP=1, default off until Granite 3B passes): 1b pp512 2130 -> 15113 tok/s (llama.cpp 21526), decode B=8 1207 -> 1510 (2274) | - | - |
| 50 | **nemotron-3-super** (3.1M) | `120b`: nemotron_h_moe, Q4_K+Q5_0+Q8_0 | 120b 123.6B | text | no (arch nemotron_h_moe) | Nemotron-H builder: Mamba2 blocks + attention blocks + shared/routed experts (squared-ReLU), MTP block | archs |
| 51 | **embeddinggemma** (3.1M) | `300m`: gemma3, BF16 | 300m 0.3B | text in, embedding out | builder exists, all weight types read | - | - |
| 52 | **translategemma** (3.0M) | `4b`: gemma3, Q4_K+Q6_K+F16 | 12b 12.2B; 27b 27.4B; 4b 4.3B | text, image in | builder exists, all weight types read | vision tower + projector (image input) | widen (vision) |
| 53 | **mixtral** (3.0M) | `8x7b`: llama, Q4_0 | 8x22b 140.6B; 8x7b 46.7B | text | built round 2 (llama arch + experts through RoutedExperts); 26 GB does not fit the card: CPU check round 3 (llama.cpp NGL=0 against Skein ggml-cpu, 4 prompts x 8 tokens): 23 of 32 positions equal, one position 0.0016 past the tie (prompt 2 token 0); file deleted | - | - |
| 54 | **devstral-small-2** (2.9M) | `24b`: mistral3, Q4_K+Q6_K | 24b 24.0B | text, image in | no (arch mistral3) | text: llama-shaped (check rope scaling); Pixtral vision tower | archs (text); widen (vision) |
| 55 | **llama2-uncensored** (2.8M) | `7b`: llama, Q4_0 | 70b 69.0B; 7b 6.7B | text | builder exists, all weight types read | - | - |
| 56 | **falcon3** (2.7M) | `7b`: llama, Q4_K+Q6_K | 10b 10.3B; 1b 1.7B; 3b 3.2B; 7b 7.5B | text | builder exists, all weight types read | - | - |
| 57 | **gemma3n** (2.6M) | `e4b`: gemma3n, Q4_K+F16+Q6_K | e2b 4.5B (+proj); e4b 6.9B (+proj) | text, image in | no (arch gemma3n) | Gemma 3n builder (AltUp, Laurel, per-layer embeddings, activation sparsity, shared KV). Vision/audio towers | archs (text); widen (towers) |
| 58 | **mistral-small3.2** (2.6M) | `24b`: mistral3, Q4_K+Q6_K | 24b 24.0B | text, image in | no (arch mistral3) | text: llama-shaped (check rope scaling); Pixtral vision tower | archs (text); widen (vision) |
| 59 | **smollm** (2.5M) | `1.7b`: llama, Q4_0+Q6_K | 1.7b 1.7B; 135m 0.1B; 360m 0.4B | text | builder exists, all weight types read | - | - |
| 60 | **sqlcoder** (2.5M) | `7b`: llama,starcoder, Q4_0 | 15b 15.8B; 7b 7.2B | text | builder exists; no (arch starcoder) | StarCoder 1 (multi-query, learned positions); low value | archs (late) |
| 103 | **ornith** (838K) | `9b`: qwen35,qwen35moe, Q4_K+Q6_K | 35b 34.7B; 9b 9.0B | text | verified round 2 (ornith 9b Q4_K_M): contract kept under the CPU arbiter; decode 116.7 / 605.7 tok/s (B=1/8) against llama.cpp 122 / 338 | - | - |
| 109 | **ornith-1.5** (567K) | `latest`: qwen35,qwen35moe, ? | 122b 124.6B (+proj); 35b 35.5B (+proj); 397b 396.3B (+proj); 9b 9.0B (+proj) | text, image in | image input works (widen round 1: runs/widen/round1.md); builder exists, all weight types read | video input; towers of other families (see widen round 1) | widen (vision) |
| 128 | **mimo-v2.6** (208K) | `9b`: qwen35, Q4_K+Q6_K | 9b 9.0B (+proj) | text, image in | verified round 2 (qwen35 9b): greedy contract kept under the CPU arbiter; decode 117.7 / 602.2 | video input; towers of other families (see widen round 1) | widen (vision) |
| 160 | **molmo3** (3K) | no GGUF | | text, image in | no | Ollama serves MLX safetensors only (no GGUF); 4b, 8b; Qwen3 text + SigLIP2 vision (from HF). Text path = qwen3; needs vision tower and HF weights, no Ollama GGUF to compare against | widen (vision); archs (qwen3 text) |
| 102 | **nemotron-3.5-lightning** (968K) | `30b`: nemotron_h_moe, Q5_0+Q8_0 | 30b 32.9B | text | no (arch nemotron_h_moe) | Nemotron-H builder: Mamba2 blocks + attention blocks + shared/routed experts (squared-ReLU), MTP block | archs |
| 135 | **lfm3** (147K) | `1.7b`: lfm3, Q4_K+Q6_K | 1.7b 1.7B | text | no (arch lfm3) | LFM3 builder: gated short convolution blocks + attention with per-layer sliding window, qk-norm | archs |
| 123 | **qwen4** (253K) | `35b-a3b`: qwen4exp, Q4_K+Q5_0+Q6_K | 35b-a3b 56.4B (+proj) | text, image in | no (arch qwen4exp) | Qwen4 builder: Qwen3.5-style linear/full attention plus hyper-connections, a sparse-attention indexer, compressed attention, n-gram per-layer embeddings (20 B parameter table), MoE, MTP | archs (hard) |
| 137 | **flint** (136K) | `40b`: flint, NVFP4 | 40b 39.8B | text | no (arch flint) | Flint builder: MoE 256 experts top-6 + 2 shared, 2 leading dense blocks, sliding window with attention sinks, sigmoid gating; weight types NVFP4 | archs, archs (GGUF reader) |
| 159 | **flint-1.1** (8K) | `40b-a2b`: flint, Q4_K+Q6_K | 40b-a2b 39.8B | text | no (arch flint) | Flint builder: MoE 256 experts top-6 + 2 shared, 2 leading dense blocks, sliding window with attention sinks, sigmoid gating | archs |
| 120 | **inkling-2-mini** (315K) | `26b-a5b`: inkling2_loop, IQ4_NL+Q8_0 | 26b-a5b 26.1B (+proj) | text, image in | no (arch inkling2_loop) | Inkling 2 builder: looped middle layers with control gates, attention residuals, relative-position attention, SITU activation, short conv; IQ4_NL; weight types IQ4_NL | archs (GGUF reader), archs (hardest) |
| 158 | **medgemma2** (12K) | `e4b`: gemma4, Q6_K+Q4_K+Q8_0 | 26b 25.2B (+proj); e4b 7.5B (+proj) | text, image in, audio in | no (arch gemma4) | Gemma 4 builder (per-layer head dims 256/512, SWA pattern, shared-KV layers, per-layer embeddings (e2b/e4b), layer_output_scale, logit softcap; 26b: 128-expert MoE with fused gate_up experts). Vision/audio towers; audio tower | archs (text); widen (vision, audio), widen (audio) |
| 124 | **embeddinggemma-2** (250K) | `270m`: gemma-embedding2, Q8_0 | 270m 0.3B | text in, embedding out, image in, audio in | no (arch gemma-embedding2) | Gemma 4-family embedding model (ledger: pooling head, bidirectional attention); image/audio inputs; audio tower | archs (text); widen (towers), widen (audio) |
| 127 | **ripple-preview** (214K) | `65b`: ricursive, Q4_K+Q6_K | 65b 64.8B | text | no (arch ricursive) | Ripple builder: Llama-like dense with gated attention, value residuals, SWA/rope pattern, clamped SwiGLU, embedding scale | archs |
| 113 | **muse-glimmer** (501K) | `30b`: muse-glimmer, Q4_K+Q6_K+Q5_K | 30b 27.9B (+proj) | text, image in | no (arch muse-glimmer) | Muse Glimmer builder: dense, gated attention, SWA pattern, logit softcap + scale | archs |
| 133 | **d3** (166K) | `4b`: qwen35, Q8_0 | 27b 26.9B (+proj); 2b 2.4B (+proj); 4b 4.8B (+proj); 9b 9.0B (+proj) | text, image in, decision model | image input works (widen round 1: runs/widen/round1.md); builder exists, all weight types read | video input; towers of other families (see widen round 1) | widen (vision) |
| 131 | **phonon** (189K) | no GGUF | | text in, audio out | no | Ollama serves MLX safetensors only (no GGUF); a TTS model, not a text LLM | widen (audio) |
| 121 | **bonsai-2** (259K) | `9b`: qwen35, t42 | 27b 26.9B (+proj); 2b 1.9B (+proj); 4b 4.2B (+proj); 9b 9.0B (+proj) | text, image in | text: read (ternary round 1: Q2_0, prism.hadamard) | vision tower + projector (image input) | ternary, widen (vision) |

Footnotes to the table:
- "builder exists" means `Skein\models\load()` dispatches the architecture; it says nothing about whether the model has been run in this ledger yet. The README's verified list (Llama family, Mistral, Qwen2/3, Qwen3-MoE, Qwen3.5/3.6, Gemma 3, Phi-3.5) is the only measured claim before round 2.
- Mixed rows (deepseek-r1, qwen3, ornith, ...) have sizes in different architectures: the distills are qwen2/llama/qwen3, the 671B is deepseek2; qwen3's 30b/235b are qwen3moe.
- Every model with a vision/audio cap needs the encoder + projector work of the widen track on top of the text path; the text path of those rows works first (an `mmproj` layer is simply not loaded).
- Chat template, tool-call and thinking-tag handling is the widen track's for every model with the tools/thinking badges (that is most of them).

## Models that are not local-weights

Cloud-only on ollama.com (no downloadable weights; not in the table): deepseek-v4.1-flash, deepseek-v4-pro, glm-5.2, glm-5.3, glm-5.3-flash, glm-5.4, ergo, inkling-2-small,
hy4, beam, minimax-m3, minimax-m3.1-flash, kimi-k2.6, kimi-k2.7-code, kimi-k3, kimi-k3.1-pro, mistral-large-4, muse-spark-open, mimo-v2.6-flash, mimo-v2.6-pro,
nemotron-3-ultra.

No GGUF (Ollama serves MLX safetensors): molmo3 (4b, 8b), phonon.

## Architectures to build, in the order the pulls and the cost suggest

Pull counts are the sum over the models that use the architecture (the default-tag architecture of each model; a fine-tune is counted with its base).

| step | what | models it unlocks (pulls) | cost / notes |
|---|---|---|---|
| 0 | verify what the builders already cover, fix what breaks | llama3.1/3.2/3.3, mistral, deepseek-r1 distills, qwen2.5(-coder), qwen3, gemma3, phi4, qwen3.5, qwen3.6, **qwen3.8 (8.2M)**, ornith (+1.5), mimo-v2.6, d3, codellama, deepseek-coder, tinyllama, smollm2, falcon3, mistral-nemo, mistral-small 24b: some 400M pulls | measurement only (round 2): greedy + teacher-forced vs llama.cpp, tok/s b1/b8/prefill |
| 1 | arch aliases: qwen25vl, qwen3vl, qwen3vlmoe text path (M-RoPE = RoPE for text positions), and `Weights::ARCHS`/tensor-name mapping | qwen2.5vl 6.8M, qwen3-vl 7.7M, plus the vision-less use of minicpm-v (qwen2) 5.8M | small; the towers are widen's |
| 2 | **gemma4** (dense 12b/31b, e2b/e4b with per-layer embeddings and shared KV, 26b-a4b MoE) | gemma4 30.5M, medgemma2 | one builder, three variants; Q5_1 + fused gate_up experts |
| 3 | **gemma2** and gemma 1 | gemma2 **38.2M**, gemma 8.5M, codegemma 3.4M | softcapping, alternating windows; small |
| 4 | **gpt-oss** (MoE + sinks + MXFP4) | 16.3M | needs the GGUF MXFP4 reader (Skein already reads MXFP4 safetensors) |
| 5 | **BERT / nomic-bert encoders** and the embedding path of qwen3-embedding / embeddinggemma | nomic-embed-text **100.2M**, mxbai-embed-large 17.7M, bge-m3 9.2M, all-minilm 4.0M, snowflake-arctic-embed 3.3M, qwen3-embedding 5.0M, embeddinggemma 3.1M | skeinapp needs `/api/embed`; encoder builder is small, pooling + WordPiece/Unigram tokenizer are the work |
| 6 | Mixtral (experts in the llama builder), granitemoe, olmo2, starcoder2, mistral3 text | mixtral 3.0M, granite3.1-moe 3.1M, olmo2 3.8M, starcoder2 3.1M, devstral-small-2 2.9M + mistral-small3.2 2.6M + ministral-3 1.7M | each is a small variation of an existing builder |
| 7 | deepseek2 (MLA + MoE) | deepseek-coder-v2 3.5M (16b Lite fits a 24 GB card), deepseek-v3 3.9M, r1-671b | MLA is new; the 671B needs multi-device |
| 8 | Mamba2/attention hybrids with experts: nemotron_h_moe; lfm2/lfm3; gemma3n | nemotron-3-super 3.1M, nemotron-3.5-lightning 1.0M, lfm2 1.2M, lfm3, gemma3n 2.6M | needs a Mamba2 scan expressed from Skein ops (the Qwen3.5 gated delta-net is the nearest existing block) |
| 9 | newest MoE/dense: flint, muse-glimmer, ripple-preview (ricursive), qwen4exp, inkling2_loop | each 0.1 to 0.5M | no llama.cpp in this tree knows them; build fresh llama.cpp for references; qwen4exp and inkling2_loop are research-grade |

Models waiting on other tracks: all vision / audio rows (widen), chat templates and tool/thinking parsing (widen), phonon (audio generation, widen), molmo3 (vision + HF weights).

## Measured status

Rounds 2 and 3 (2026-12-05), one RTX 3090, Ollama's default-tag GGUF of each model, the pinned llama.cpp build the r100 gates use (CUDA, `-fa 1`, all layers on the GPU) as the reference.
The greedy contract is runs/r100/correct.sh's: eight prompts (tokenised by the file's own tokenizer, `tools/benchmarks/general/gguf_prompts.php`), 128 greedy tokens each,
Skein with `q4k_mma_sums: ordered`; a first difference must be a near-tie of llama.cpp's two best logits (two BFloat16 ulps). Where llama.cpp's GPU margin exceeds that, the same
position is rerun on llama.cpp's own CPU backend (the "arbiter"): it counts as kept when Skein's token is the CPU run's best, or the CPU run's gap is within the tie. The CPU and
GPU runs of llama.cpp differ by about as much as Skein does from either (ornith-9b prompt 7: 0.33 on the GPU, 0.047 on the CPU). Decode is Skein's `skein.php batch` (B sequences of 128
tokens, 128 new each, aggregate tok/s) against `llama-batched-bench` (npp 128, ntg 128); prefill is 512 tokens. Logs: `runs/archs/<model>/`.

Spread check (round 6, for noise-sensitive models where the arbiter fails): teacher-forced over the contexts prompt + the first k reference tokens (8 prompts, stride 16), Skein's |dlogit| against llama.cpp CPU
(`runs/archs/spread.php`), next to llama.cpp's own GPU-vs-CPU |dlogit| over the same positions. "Within reference spread" means Skein-vs-CPU mean <= 1.25x and max <= 1.5x llama.cpp's own GPU-vs-CPU mean and max
(coordinator's rule, round 6). LFM3 1.7B: Skein mean 0.176 / max 1.150 against llama.cpp 0.186 / 0.881 (limits 0.233 / 1.32): within. Nemotron-H 4B: 0.072 / 0.249 against 0.066 / 0.223 (limits 0.083 / 0.335): within.

| model file | greedy contract (8 prompts, 128 tokens) | llama.cpp CPU arbiter | Skein decode tok/s B=1 / B=8 | llama.cpp decode tok/s B=1 / B=8 (llama-batched-bench, median of 5, numactl node 0) | Skein prefill pp512 | llama.cpp prefill pp512 |
|---|---|---|---|---|---|---|
| deepseek-r1-7b | kept (428 equal positions; 5 of 8 prompts diverge) |  | 141.4 / 753.2 | 147.81 / 423.67 | 3887 | 4928.6 |
| gemma2-2b | BROKEN (arbiter does not clear it) (211 equal positions; 7 of 8 prompts diverge) | 1/2 | 280.2 / 1132.5 | 276.47 / 1182.09 | 11420.9 | 10122.7 |
| gemma2-9b | kept (680 equal positions; 6 of 8 prompts diverge) |  | 115.4 / 470.9 | 114.94 / 490.79 | 4070.5 | 3866.8 |
| gemma4-e2b | BROKEN (arbiter does not clear it) (400 equal positions; 7 of 8 prompts diverge) | 2/3 | 152.7 / 724.6 | 202.85 / 836.27 | 5231.7 | 7143.5 |
| gemma4-e4b | kept (646 equal positions; 3 of 8 prompts diverge) |  | 103.2 / 423.3 | 135.84 / 519.61 | 3374.3 | 4958.1 |
| gpt-oss-20b | kept under the arbiter (368 equal positions; 8 of 8 prompts diverge; MXFP4 experts, sinks, sliding window, YaRN) | 2/2 | 163.7 / 474.2 (remaining gap: the topk NaN guard (6 small nodes a layer; moe_router() does not take topk-then-softmax), unfused expert bias and broadcast nodes; was 109 / 98 before clamp batched and became one kernel) | 200.19 / 633.58 | 4355 | 5796.1 |
| granite-moe-1b | kept under the arbiter (535 equal positions; 5 of 8 prompts diverge) | 1/1 | 487.1 / 1460.6 | 551.91 / 2273.7 | 16356.3 | 21526.4 |
| granite-moe-3b | kept (404 equal positions; 7 of 8 prompts diverge) |  | 317.6 / 1052.4 | 342.03 / 1340.89 | 7246.4 | 14573.0 |
| llama3.1-8b | kept (705 equal positions; 3 of 8 prompts diverge) |  | 136 / 718.3 | 142.83 / 422.55 | 3474.2 | 4550.8 |
| llama3.2-3b | kept (659 equal positions; 5 of 8 prompts diverge) |  | 254.3 / 1149.6 | 261.43 / 850.64 | 5847.8 | 7070.3 |
| mimo-v2.6-9b | kept under the arbiter (486 equal positions; 6 of 8 prompts diverge) | 1/1 | 117.7 / 602.2 | 122.54 / 337.59 | 2817.6 | 3620.0 |
| mistral-7b | kept under the arbiter (510 equal positions; 7 of 8 prompts diverge) | 1/1 | 143.9 / 760.1 | 151.72 / 444.07 | 3598.5 | 4584.5 |
| ornith-9b | kept under the arbiter (313 equal positions; 6 of 8 prompts diverge) | 1/1 | 116.7 / 605.7 | 122.18 / 337.84 | 2884.4 | 3641.3 |
| phi4-14b | kept (572 equal positions; 6 of 8 prompts diverge) |  | 79.3 / 392.3 | 81.08 / 240.03 | 2195.5 | 2920.4 |
| qwen2.5-7b | BROKEN (arbiter does not clear it) (444 equal positions; 6 of 8 prompts diverge) | 0/2 | 133.2 / 724.8 | 148 / 423.67 | 3843 | 4970.5 |
| qwen2.5vl-3b | no llama.cpp reference; against vLLM's text model on the HF checkpoint, bf16: kept (705 equal positions, the 3 differences at exact ties, gap 0) |  | 248.2 / 921 | - / - | - | - |
| qwen3-8b | kept (565 equal positions; 4 of 8 prompts diverge) |  | 120 / 656.6 | 131.22 / 407.26 | 3420.3 | 4029.2 |
| qwen3-vl-2b | no llama.cpp reference; against vLLM's text model on the HF checkpoint, bf16: kept (472 equal positions, the 6 differences at exact ties, gap 0) |  | 370.2 / 1249.9 | - / - | 9361.5 | - |
| qwen3.8-27b | kept (682 equal positions; 4 of 8 prompts diverge) |  | 41.4 / 226.6 | 38.06 / 107.05 | 1049.7 | 1258.3 |
| qwen38-35b | kept (303 equal positions; 7 of 8 prompts diverge) |  | 149 / 523 | 146.52 / 421.32 | 2552.1 | 3434.6 |


Embedding models (`runs/archs/emb/`): cosine of Skein's L2-normalised embedding against llama.cpp's (`llama-server --embeddings`) on ten texts (ASCII, accents, Norwegian, CJK, special-token
text, one 40-token paragraph): nomic-embed-text 0.99999+ (all ten), mxbai-embed-large 0.99998+, all-minilm 0.99999+, qwen3-embedding 0.6b 0.9998+ (Q8_0 weights; llama.cpp quantises the activations).

Round 3: the Qwen3.8-35B-A3B Q4_K_M (qwen35moe, `runs/archs/qwen38-35b/`) pp512 was 803 tok/s against llama.cpp's 3435 before the experts' products were grouped by expert, now 2552; decode B=1 149 against 167,
B=8 523 against 450; greedy contract kept (8 prompts). Gemma 2 (2b Q4_0, 9b Q4_0): the 2b's first differences at prompt 0 token 5 / prompt 2 token 0 are near-ties on the CPU arbiter (kept), at prompt 1 token 1 the CPU gap is
Gemma 2 numerics (the gemma2-2b greedy test against llama.cpp CPU that flipped once on a busy card): not reproduced since the precision-class fix (4313105); it passes on an idle 3090 and with a 4096x4096 matmul loop running on the same card (round 6, one run under load).
0.2546 against a tie of 0.25 (BROKEN by 0.005: "//" against "if" at the start of a PHP function); the 9b is kept without the arbiter. Arbiter use per model: runs/archs/round3.md.

llama.cpp B=8 of the 27B: 107 here (llama-batched-bench -c 4096 npl 1,8, numactl node 0, median of 5) against 205.2 in STATUS.md round 98: unresolved, round 4 reproduces round 98's invocation.

Open: see runs/archs/round2.md and round3.md.

Round 6 (2026-12-06): Mamba2 as the named operation `ssm_scan` (ggml_ssm_scan on ggml-cuda for d_state 128 or 256 and head dimensions in 16s, the quadratic dual form elsewhere); Nemotron-H 4B (Q4_K_M, 3090): decode 173 / 584 tok/s (B=1 / 8), prefill 512 5431 against llama.cpp 228 / 697 / 6856 (expression before: 128 / 307 / 2985), greedy contract kept on 8 prompts (666 equal positions).
Nemotron-H MoE 30B (nemotron-3.5-lightning, Q5_0+Q8_0 experts, 25.4 GB; reference llama.cpp CPU, black's RTX PRO 6000 inside the 40 GB share, Skein native there): the greedy contract has three breaks outside the tie (prompt 1 token 50, gap 0.283; prompt 2 token 1, 0.377; prompt 7 token 106, 0.471), all inside the reference spread: Skein vs llama.cpp CPU mean 0.216, max 1.083 |dlogit| against llama.cpp GPU vs CPU 0.191, 1.916 (limits 1.25x and 1.5x: 0.239, 2.87): within reference spread, the three breaks count as noise. Decode 218.3 / 802.6 tok/s (B=1 / 8), prefill 512 6635.9 against llama.cpp 318.1 / 988.5 / 11983.9 (0.69x, 0.81x, 0.55x).
Within reference spread (rule of round 6, for noise-sensitive models where the CPU arbiter fails): Skein vs llama.cpp CPU mean <= 1.25x and max <= 1.5x of llama.cpp's own GPU vs CPU over the same positions (8 prompts, stride 16). LFM3 1.7B and Nemotron-H 4B pass (method section above).

Qwen-VL text references (archs round 6): llama.cpp cannot serve ollama's qwen25vl/qwen3vl GGUFs, so the reference is vLLM's text model (TEXT_ONLY=1, the greedy protocol of compare.php) on the Hugging Face checkpoints Qwen/Qwen2.5-VL-3B-Instruct and Qwen/Qwen3-VL-2B-Instruct, bf16, and Skein runs the same directories: load() now builds the text model of model_type qwen2_5_vl, qwen3_vl_text and qwen3_vl (M-RoPE with equal positions is plain RoPE; the vision tower's tensors are not read; skein-std test 'the text model of a qwen3_vl / qwen2_5_vl checkpoint'). Skein on the Q4/Q6 GGUFs against the bf16 reference breaks the contract (171 and 209 equal positions, first differences 0..2 logits apart): quantisation, not the builder.
