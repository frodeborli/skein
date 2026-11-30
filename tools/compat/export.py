# SPDX-License-Identifier: MIT OR Apache-2.0
# The compatibility survey's exporter: builds each architecture of ARCHS with tiny dimensions and random weights (seed 0, no download), runs it
# in torch, exports it to ONNX (torch.onnx dynamo first, then the legacy TorchScript exporter) and writes <out>/<arch>/:
#   model.onnx        static shapes (the shapes of the inputs below)
#   model_dyn.onnx    the same with the dimensions of ARCHS[...]['dynamic'] symbolic (only where an arch names some)
#   io.npz            the inputs under the model's input names, and torch's outputs as out0, out1 ...
#   meta.json         the exporter used, export errors, the operator histogram, ONNX Runtime's agreement with torch (separates exporter bugs from
#                     Skein's), the routes besides ONNX (model_type builder, recipe, tokenizer kind) and what the architecture needs (notes)
# usage: python export.py <out dir> [arch ...]      (tools/compat/run.sh runs it and then run.php)
# Requirements: tools/compat/requirements.txt. Runs on the CPU.
import json, os, sys, traceback, warnings, contextlib, time
import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
torch.set_grad_enabled(False)
torch.distributions.Distribution.set_default_validate_args(False)   # (Gemma 3n's icdf of a constant: the argument checks do not export)
ARCHS = {}


def arch(name, **meta):
    def reg(fn):
        ARCHS[name] = dict(build=fn, **meta)
        return fn
    return reg


class Wrap(nn.Module):
    """forward(*tensors) -> tuple of tensors: the model's call with fixed keyword arguments, the outputs picked by pick()"""
    def __init__(self, m, names, pick, **fixed):
        super().__init__()
        self.m, self.names, self.pick, self.fixed = m, names, pick, fixed

    def forward(self, *xs):
        o = self.m(**dict(zip(self.names, xs)), **self.fixed)
        r = self.pick(o)
        return tuple(r) if isinstance(r, (tuple, list)) else (r,)


SEQ = 8   # the length of the token inputs of the decoder LLMs and RNNs; "<arch>@<n>" on the command line sets it (the scaling runs)


def ids(n=None, vocab=100, batch=1, seed=1):
    n = SEQ if n is None else n
    g = torch.Generator().manual_seed(seed)
    return torch.randint(3, vocab, (batch, n), generator=g)


def rnd(*shape, seed=2):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g)


def logits(o):
    return o.logits


def hidden(o):
    return o.last_hidden_state


def eager(c):
    """the plain-torch attention; MoE experts as transformers' batched_mm (each token's experts' weights gathered: static shapes). Its default
    (grouped_mm) is a custom op no exporter knows, and "eager" loops over the experts that got tokens (a data-dependent shape: neither exports)"""
    for x in [c] + [getattr(c, k) for k in ("text_config", "vision_config", "audio_config") if hasattr(c, k)]:
        x._attn_implementation = "eager"
        if any("expert" in k for k in x.to_dict()):
            x._experts_implementation = "batched_mm"
    return c


def causal_lm(cfg_cls, n=None, **cfg):
    import transformers as T
    torch.manual_seed(0)
    c = getattr(T, cfg_cls)(**cfg)
    m = T.AutoModelForCausalLM.from_config(eager(c)).eval()
    x = ids(n, c.vocab_size)
    return Wrap(m, ["input_ids"], logits, use_cache=False), (x,), ["input_ids"]


LLM = dict(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
           max_position_embeddings=256, tie_word_embeddings=False)


# ---- decoder LLMs ----

@arch("llama", modality="text LLM", route="builder", tokenizer="BPE (byte-level)", dynamic={"input_ids": {1: "seq"}},
      needs="baseline: RMSNorm, RoPE, GQA, SwiGLU")
def _():
    return causal_lm("LlamaConfig", **LLM)


@arch("qwen3_5", modality="text LLM (hybrid)", route="builder + recipe", tokenizer="BPE (byte-level)", dynamic={"input_ids": {1: "seq"}},
      needs="Gated DeltaNet (linear attention, short conv) + gated full attention every 4th layer")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.Qwen3_5TextConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                            head_dim=16, linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
                            max_position_embeddings=256, tie_word_embeddings=False)
    m = T.Qwen3_5ForCausalLM(eager(c)).eval()
    return Wrap(m, ["input_ids"], logits, use_cache=False), (ids(None, 128),), ["input_ids"]


@arch("deepseek_v3", modality="text LLM (MoE)", route="none", tokenizer="BPE (byte-level)", dynamic={"input_ids": {1: "seq"}},
      needs="MLA (low-rank q/kv, decoupled RoPE, latent KV cache), sigmoid router with group-limited top-k and bias correction, shared expert, first k dense layers")
def _():
    return causal_lm("DeepseekV3Config", vocab_size=128, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, num_hidden_layers=3,
                     first_k_dense_replace=1, num_attention_heads=4, num_key_value_heads=4, n_routed_experts=8, n_shared_experts=1, num_experts_per_tok=2,
                     n_group=2, topk_group=1, q_lora_rank=32, kv_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16,
                     max_position_embeddings=256, tie_word_embeddings=False)


def real_rope_llama4():
    """Llama 4's RoPE in real arithmetic (the same values): transformers writes it with complex tensors (torch.polar, view_as_complex), which
    neither ONNX exporter takes. An exporter workaround, not a Skein one: Skein has complex dtypes, ONNX has none."""
    import transformers.models.llama4.modeling_llama4 as L

    def rope_forward(self, x, position_ids):
        f = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        return torch.stack([torch.cos(f), torch.sin(f)], -1) * self.attention_scaling

    def apply(xq, xk, cis):
        c, s = cis[:, :, None, :, 0], cis[:, :, None, :, 1]
        def rot(x):
            p = x.float().reshape(*x.shape[:-1], -1, 2)
            a, b = p[..., 0], p[..., 1]
            return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(3).type_as(x)
        return rot(xq), rot(xk)
    L.Llama4TextRotaryEmbedding.forward = rope_forward
    L.apply_rotary_emb = apply


@arch("llama4", modality="text LLM (MoE)", route="none", tokenizer="BPE (byte-level)", dynamic={"input_ids": {1: "seq"}},
      needs="sigmoid top-1 router + shared expert, chunked local attention (8192) interleaved with NoPE global layers, QK L2 norm, attention temperature tuning")
def _():
    import transformers as T
    torch.manual_seed(0)
    real_rope_llama4()
    c = T.Llama4TextConfig(vocab_size=128, hidden_size=64, intermediate_size=64, intermediate_size_mlp=128, num_hidden_layers=4, num_attention_heads=4,
                           num_key_value_heads=2, head_dim=16, num_local_experts=4, num_experts_per_tok=1, interleave_moe_layer_step=1,
                           attention_chunk_size=4, no_rope_layers=None, max_position_embeddings=256, tie_word_embeddings=False)
    m = T.Llama4ForCausalLM(eager(c)).eval()
    return Wrap(m, ["input_ids"], logits, use_cache=False), (ids(None, 128),), ["input_ids"]


@arch("gemma3", modality="text LLM", route="builder (GGUF only)", tokenizer="BPE (SentencePiece)", dynamic={"input_ids": {1: "seq"}},
      needs="sliding window (local) + global layers 5:1, two RoPE bases, sandwich norms, logit soft-capping off")
def _():
    return causal_lm("Gemma3TextConfig", vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=6, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, sliding_window=4, max_position_embeddings=256)


@arch("gemma3n", modality="text LLM", route="none", tokenizer="BPE (SentencePiece)", dynamic={"input_ids": {1: "seq"}},
      needs="AltUp (4 parallel streams, predict/correct), LAuReL low-rank residual, per-layer embeddings, KV sharing across layers, activation sparsity (gaussian top-k), sliding + global")
def _():
    import transformers as T
    torch.manual_seed(0)
    import statistics
    import transformers.models.gemma3n.modeling_gemma3n as G

    def gaussian_topk(self, x):   # the same cutoff, its normal quantile a Python constant: torch's icdf (erfinv) of a constant does not export
        q = statistics.NormalDist().inv_cdf(float(self.activation_sparsity))
        return nn.functional.relu(x - (x.mean(-1, keepdim=True) + x.std(-1, keepdim=True, unbiased=False) * q))
    G.Gemma3nTextMLP._gaussian_topk = gaussian_topk
    c = T.Gemma3nTextConfig(vocab_size=128, vocab_size_per_layer_input=128, hidden_size=64, hidden_size_per_layer_input=8, intermediate_size=128,
                            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, sliding_window=4, num_kv_shared_layers=2,
                            layer_types=["sliding_attention", "full_attention", "sliding_attention", "full_attention"],
                            activation_sparsity_pattern=[0.95, 0.95, 0.0, 0.0], laurel_rank=8, altup_num_inputs=4, max_position_embeddings=256)
    m = T.Gemma3nForCausalLM(eager(c)).eval()
    return Wrap(m, ["input_ids"], logits, use_cache=False), (ids(None, 128),), ["input_ids"]


@arch("gpt_oss", modality="text LLM (MoE)", route="none", tokenizer="BPE (o200k, tiktoken)", dynamic={"input_ids": {1: "seq"}},
      needs="sliding + full layers, attention sinks (learned per-head logit), softmax-after-top-k router, clamped SwiGLU with alpha, MXFP4 expert weights, YaRN")
def _():
    return causal_lm("GptOssConfig", vocab_size=128, hidden_size=64, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                     num_key_value_heads=2, head_dim=16, num_local_experts=4, num_experts_per_tok=2, sliding_window=4,
                     layer_types=["sliding_attention", "full_attention"], max_position_embeddings=256, tie_word_embeddings=False)


@arch("qwen3_next", modality="text LLM (hybrid MoE)", route="none (qwen3_5's builder has the same layers)", tokenizer="BPE (byte-level)",
      dynamic={"input_ids": {1: "seq"}}, needs="Gated DeltaNet + gated attention 3:1, high-sparsity MoE with shared expert gate, zero-centred RMSNorm")
def _():
    return causal_lm("Qwen3NextConfig", vocab_size=128, hidden_size=64, intermediate_size=128, moe_intermediate_size=32, shared_expert_intermediate_size=32,
                     num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16, num_experts=4, num_experts_per_tok=2,
                     linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16, decoder_sparse_step=1,
                     max_position_embeddings=256, tie_word_embeddings=False)


@arch("lfm2", modality="text LLM (hybrid)", route="none", tokenizer="BPE (byte-level)", dynamic={"input_ids": {1: "seq"}},
      needs="gated short causal Conv1d blocks (conv state cache) + GQA attention layers")
def _():
    return causal_lm("Lfm2Config", vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                     layer_types=["conv", "full_attention", "conv", "full_attention"], max_position_embeddings=256, tie_word_embeddings=False)


# ---- state-space and recurrent ----

@arch("mamba2", modality="text SSM", route="none", tokenizer="BPE (byte-level)", dynamic={"input_ids": {1: "seq"}},
      needs="selective scan (SSD, chunked), causal depthwise Conv1d, gated RMSNorm, conv + SSM state caches")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.Mamba2Config(vocab_size=128, hidden_size=64, state_size=16, num_hidden_layers=2, num_heads=8, head_dim=16, expand=2, n_groups=1, chunk_size=4)
    m = T.Mamba2ForCausalLM(eager(c)).eval()
    return Wrap(m, ["input_ids"], logits, use_cache=False), (ids(None, 128),), ["input_ids"]


@arch("falcon_h1", modality="text LLM (hybrid SSM)", route="none", tokenizer="BPE (byte-level)", dynamic={"input_ids": {1: "seq"}},
      needs="Mamba2 mixer and attention in parallel in every layer, muP multipliers")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.FalconH1Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=16, mamba_d_ssm=64, mamba_n_heads=4, mamba_d_head=16, mamba_d_state=16, mamba_n_groups=1, mamba_chunk_size=4,
                         max_position_embeddings=256, tie_word_embeddings=False)
    m = T.FalconH1ForCausalLM(eager(c)).eval()
    return Wrap(m, ["input_ids"], logits, use_cache=False), (ids(None, 128),), ["input_ids"]


@arch("nemotron_h", modality="text LLM (hybrid SSM)", route="none", tokenizer="BPE (byte-level)", dynamic={"input_ids": {1: "seq"}},
      needs="Mamba2 / attention / MLP (squared ReLU) layers by pattern")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.NemotronHConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, hybrid_override_pattern="M-*-",
                          num_attention_heads=4, num_key_value_heads=2, head_dim=16, mamba_num_heads=4, mamba_head_dim=16, ssm_state_size=16,
                          n_groups=1, chunk_size=4, max_position_embeddings=256, tie_word_embeddings=False)
    m = T.NemotronHForCausalLM(eager(c)).eval()
    return Wrap(m, ["input_ids"], logits, use_cache=False), (ids(None, 128),), ["input_ids"]


class RWKV7Block(nn.Module):
    """RWKV-7 "Goose" time mixing (generalised delta rule) and channel mixing, written from the paper (arXiv 2503.14456), as a reference
    in plain torch: the recurrence S_t = S_{t-1} (diag(w_t) - k^_t^T (a_t * k^_t)) + v_t^T k_t, y_t = S_t r_t, per head, then GroupNorm,
    the r k v bonus and an output gate. Low-rank (LoRA) projections for decay, in-context learning rate, value residual and gate."""
    def __init__(s, C, H, layer):
        super().__init__()
        s.C, s.H, s.N, s.layer = C, H, C // H, layer
        def lora(r):
            return nn.Sequential(nn.Linear(C, r, bias=False), nn.Tanh(), nn.Linear(r, C, bias=False))
        s.ln1, s.ln2 = nn.LayerNorm(C), nn.LayerNorm(C)
        s.mix = nn.Parameter(torch.rand(6, C) * 0.5)      # token shift mixes for r w k v a g
        s.r, s.k, s.v, s.o = (nn.Linear(C, C, bias=False) for _ in range(4))
        s.w0, s.w_lora = nn.Parameter(torch.randn(C) * 0.5 - 0.5), lora(8)
        s.a0, s.a_lora = nn.Parameter(torch.zeros(C)), nn.Sequential(nn.Linear(C, 8, bias=False), nn.Linear(8, C, bias=False))
        s.v0, s.v_lora = nn.Parameter(torch.ones(C)), nn.Sequential(nn.Linear(C, 8, bias=False), nn.Linear(8, C, bias=False))
        s.g_lora = nn.Sequential(nn.Linear(C, 8, bias=False), nn.Sigmoid(), nn.Linear(8, C, bias=False))
        s.k_k, s.k_a, s.r_k = nn.Parameter(torch.rand(C)), nn.Parameter(torch.rand(C)), nn.Parameter(torch.randn(C) * 0.1)
        s.gn = nn.GroupNorm(H, C, eps=64e-5)
        s.cmix = nn.Parameter(torch.rand(C) * 0.5)
        s.ck, s.cv = nn.Linear(C, 4 * C, bias=False), nn.Linear(4 * C, C, bias=False)

    def forward(s, x, v_first):
        B, T, C = x.shape
        H, N = s.H, s.N
        h = s.ln1(x)
        xx = torch.nn.functional.pad(h, (0, 0, 1, -1)) - h           # token shift
        xr, xw, xk, xv, xa, xg = (h + xx * s.mix[i] for i in range(6))
        r, k, v = s.r(xr), s.k(xk), s.v(xv)
        w = torch.exp(-0.606531 * torch.sigmoid(s.w0 + s.w_lora(xw)))   # decay in (exp(-0.6), 1)
        if s.layer == 0:
            v_first = v
        else:
            v = v + (v_first - v) * torch.sigmoid(s.v0 + s.v_lora(xv))
        a = torch.sigmoid(s.a0 + s.a_lora(xa))
        g = s.g_lora(xg)
        kk = torch.nn.functional.normalize((k * s.k_k).view(B, T, H, N), dim=-1).view(B, T, C)
        k = k * (1 + (a - 1) * s.k_a)
        S = torch.zeros(B, H, N, N)
        ys = []
        rr, ww, kk_, vv, aa, kk2 = (t.view(B, T, H, N) for t in (r, w, k, v, a, kk))
        for t in range(T):                                              # the recurrence, one step per token
            wt, kt, vt, rt, at, kkt = ww[:, t], kk_[:, t], vv[:, t], rr[:, t], aa[:, t], kk2[:, t]
            sa = torch.einsum("bhij,bhj->bhi", S, -kkt)                 # S a with a = -k^
            S = S * wt[:, :, None, :] + sa[..., None] * (kkt * at)[:, :, None, :] + vt[..., None] * kt[:, :, None, :]
            ys.append(torch.einsum("bhij,bhj->bhi", S, rt))
        y = torch.stack(ys, 1).reshape(B * T, C)
        y = s.gn(y).view(B, T, C)
        y = y + ((rr * kk_ * s.r_k.view(H, N)).sum(-1, keepdim=True) * vv).view(B, T, C)
        x = x + s.o(y * g)
        h = s.ln2(x)
        xx = torch.nn.functional.pad(h, (0, 0, 1, -1)) - h
        x = x + s.cv(torch.relu(s.ck(h + xx * s.cmix)) ** 2)
        return x, v_first


class RWKV7(nn.Module):
    def __init__(s, V=128, C=64, H=4, L=2):
        super().__init__()
        s.emb, s.ln0 = nn.Embedding(V, C), nn.LayerNorm(C)
        s.blocks = nn.ModuleList(RWKV7Block(C, H, i) for i in range(L))
        s.ln_out, s.head = nn.LayerNorm(C), nn.Linear(C, V, bias=False)

    def forward(s, input_ids):
        x = s.ln0(s.emb(input_ids))
        v_first = torch.zeros_like(x)
        for b in s.blocks:
            x, v_first = b(x, v_first)
        return s.head(s.ln_out(x))


@arch("rwkv7", modality="text RNN", route="none", tokenizer="RWKV trie (greedy longest match)", dynamic={"input_ids": {1: "seq"}},
      needs="generalised delta-rule recurrence per head (a matrix state), token shift, GroupNorm, low-rank gates; not in transformers: a reference written from the paper")
def _():
    torch.manual_seed(0)
    m = RWKV7().eval()
    return Wrap(m, ["input_ids"], lambda o: o), (ids(None, 128),), ["input_ids"]


# ---- encoders and encoder-decoders ----

@arch("bert", modality="text encoder", route="none", tokenizer="WordPiece", dynamic={"input_ids": {1: "seq"}, "attention_mask": {1: "seq"}},
      needs="post-LN encoder, absolute + token type embeddings, padding mask, pooled output")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.BertConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=64)
    m = T.BertModel(eager(c)).eval()
    mask = torch.ones(1, 8, dtype=torch.int64)
    mask[0, 6:] = 0
    return Wrap(m, ["input_ids", "attention_mask"], lambda o: (o.last_hidden_state, o.pooler_output)), (ids(8, 128), mask), ["input_ids", "attention_mask"]


@arch("modernbert", modality="text encoder", route="none", tokenizer="BPE (byte-level)", dynamic={"input_ids": {1: "seq"}, "attention_mask": {1: "seq"}},
      needs="alternating local (sliding 128) / global attention, RoPE, GeGLU, unpadding")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.ModernBertConfig(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=4, local_attention=4,
                           global_attn_every_n_layers=3, max_position_embeddings=256, pad_token_id=0)
    m = T.ModernBertModel(eager(c)).eval()
    return Wrap(m, ["input_ids", "attention_mask"], hidden), (ids(8, 128), torch.ones(1, 8, dtype=torch.int64)), ["input_ids", "attention_mask"]


@arch("t5", modality="text encoder-decoder", route="none", tokenizer="Unigram (SentencePiece)", dynamic={"input_ids": {1: "src"}, "decoder_input_ids": {1: "tgt"}},
      needs="relative position buckets (learned bias), RMS-style LayerNorm, cross-attention, encoder-decoder generation loop")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.T5Config(vocab_size=128, d_model=64, d_kv=16, d_ff=128, num_layers=2, num_decoder_layers=2, num_heads=4, relative_attention_num_buckets=8,
                   feed_forward_proj="gated-gelu", tie_word_embeddings=False, decoder_start_token_id=0)
    m = T.T5ForConditionalGeneration(eager(c)).eval()
    return Wrap(m, ["input_ids", "decoder_input_ids"], logits, use_cache=False), (ids(8, 128), ids(4, 128, seed=3)), ["input_ids", "decoder_input_ids"]


@arch("whisper", modality="speech encoder-decoder", route="none", tokenizer="BPE (byte-level)", dynamic={"decoder_input_ids": {1: "tgt"}},
      needs="log-mel spectrogram (STFT, mel filterbank) on the host, Conv1d stem with GELU, sinusoidal + learned positions, cross-attention")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.WhisperConfig(vocab_size=128, d_model=64, encoder_layers=2, decoder_layers=2, encoder_attention_heads=4, decoder_attention_heads=4,
                        encoder_ffn_dim=128, decoder_ffn_dim=128, num_mel_bins=16, max_source_positions=16, max_target_positions=32,
                        decoder_start_token_id=1, pad_token_id=0, eos_token_id=2, bos_token_id=1)
    m = T.WhisperForConditionalGeneration(eager(c)).eval()
    return Wrap(m, ["input_features", "decoder_input_ids"], logits, use_cache=False), (rnd(1, 16, 32), ids(4, 128, seed=3)), ["input_features", "decoder_input_ids"]


@arch("mimi", modality="audio codec", route="none", tokenizer="none (waveform)", dynamic=None,
      needs="SEANet Conv1d / ConvTranspose1d encoder-decoder with causal padding, transformer with sliding window, split residual vector quantiser (nearest codebook = argmin of distances)")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.MimiConfig(hidden_size=32, num_filters=8, codebook_size=64, codebook_dim=32, vector_quantization_hidden_dimension=32, num_quantizers=4, num_semantic_quantizers=1,
                     num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, head_dim=8, intermediate_size=64, sliding_window=8,
                     upsampling_ratios=[4, 2], frame_rate=12.5, sampling_rate=800, upsample_groups=32, use_cache=False)
    m = T.MimiModel(eager(c)).eval()
    # (exporter workaround) MimiConv1d keeps its padding arithmetic in 0-d int64 buffers, which torch.export treats as data: make them
    # Python ints and compute the extra padding with math.ceil (the same values)
    import math
    import transformers.models.mimi.modeling_mimi as Mi
    for mod in m.modules():
        for k in ("stride", "kernel_size", "padding_total", "padding_right", "padding_left"):
            v = getattr(mod, k, None)
            if isinstance(v, torch.Tensor) and v.ndim == 0 and not v.is_floating_point():
                if k in mod._buffers:
                    del mod._buffers[k]
                object.__setattr__(mod, k, int(v))

    def extra(self, x):
        n = math.ceil((x.shape[-1] - self.kernel_size + self.padding_total) / self.stride + 1) - 1
        return n * self.stride + self.kernel_size - self.padding_total - x.shape[-1]
    Mi.MimiConv1d._get_extra_padding_for_conv1d = extra
    # 800 Hz / 8 (the SEANet ratios) = 100 encoder frames a second, downsampled 8x to the frame rate 12.5: 640 samples are 10 frames
    return Wrap(m, ["input_values"], lambda o: (o.audio_values, o.audio_codes)), (rnd(1, 1, 640),), ["input_values"]


# ---- vision ----

@arch("siglip", modality="vision encoder", route="none", tokenizer="none (image: resize, normalise)", dynamic=None,
      needs="Conv2d patch embedding, learned positions, pre-LN encoder, attention-pooling head (MAP)")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.SiglipVisionConfig(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, image_size=32, patch_size=8)
    m = T.SiglipVisionModel(eager(c)).eval()
    return Wrap(m, ["pixel_values"], lambda o: (o.last_hidden_state, o.pooler_output)), (rnd(1, 3, 32, 32),), ["pixel_values"]


@arch("qwen2_5_vl_vision", modality="vision tower (VLM)", route="none", tokenizer="none (image: smart resize, patchify, grid_thw)", dynamic=None,
      needs="Conv3d patch embedding (temporal patch 2), 2D RoPE, window attention with full-attention layers, cu_seqlens from grid_thw, 2x2 patch merger")
def _():
    import transformers as T
    from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import Qwen2_5_VisionTransformerPretrainedModel
    torch.manual_seed(0)
    c = T.Qwen2_5_VLConfig().vision_config.__class__(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=64, patch_size=4,
                                                     window_size=16, fullatt_block_indexes=[1], spatial_merge_size=2, temporal_patch_size=2, in_chans=3)
    m = Qwen2_5_VisionTransformerPretrainedModel(eager(c)).eval()
    grid = torch.tensor([[1, 8, 8]])                   # one image of 8 x 8 patches (32 x 32 pixels)
    x = rnd(64, 3 * 2 * 4 * 4)
    return Wrap(m, ["hidden_states"], lambda o: o.pooler_output if hasattr(o, "pooler_output") else o, grid_thw=grid), (x,), ["hidden_states"]


@arch("qwen2_5_vl", modality="vision-language", route="none", tokenizer="BPE (byte-level) + chat template + image tokens", dynamic=None,
      needs="vision tower + text model with M-RoPE (3D positions from get_rope_index), image features scattered into the token embeddings")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.Qwen2_5_VLConfig(text_config=dict(vocab_size=160, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                            num_key_value_heads=2, max_position_embeddings=256, rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}),
                           vision_config=dict(depth=2, hidden_size=64, intermediate_size=128, num_heads=4, out_hidden_size=64, patch_size=4, window_size=16,
                                              fullatt_block_indexes=[1], spatial_merge_size=2, temporal_patch_size=2),
                           image_token_id=150, video_token_id=151, vision_start_token_id=152, vision_end_token_id=153, tie_word_embeddings=False)
    m = T.Qwen2_5_VLForConditionalGeneration(eager(c)).eval()
    tok = torch.cat([ids(3, 100), torch.tensor([[152] + [150] * 16 + [153]]), ids(3, 100, seed=4)], 1)   # 8 x 8 patches merged 2 x 2: 16 image tokens
    grid = torch.tensor([[1, 8, 8]])
    return Wrap(m, ["input_ids", "pixel_values", "image_grid_thw"], logits, use_cache=False), (tok, rnd(64, 96), grid), ["input_ids", "pixel_values", "image_grid_thw"]


@arch("qwen2_5_vl_text", modality="vision-language (text part)", route="none", tokenizer="BPE (byte-level)", dynamic=None,
      needs="the text model on image-merged embeddings with M-RoPE: the 3D position ids (get_rope_index) and the embedding merge computed on the host, "
            "the data-dependent steps of qwen2_5_vl moved out of the graph")
def _():
    import transformers as T
    torch.manual_seed(0)
    c = T.Qwen2_5_VLConfig(text_config=dict(vocab_size=160, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                            num_key_value_heads=2, max_position_embeddings=256, rope_scaling={"type": "mrope", "mrope_section": [2, 3, 3]}),
                           vision_config=dict(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64), tie_word_embeddings=False)
    m = T.Qwen2_5_VLForConditionalGeneration(eager(c)).eval()
    pos = torch.stack([torch.cat([torch.arange(3), torch.full((4,), 3), torch.arange(4, 5)]),       # t: text 0..2, an image's 4 tokens at 3, text 4
                       torch.cat([torch.arange(3), torch.tensor([3, 3, 4, 4]), torch.arange(4, 5)]),   # h
                       torch.cat([torch.arange(3), torch.tensor([3, 4, 3, 4]), torch.arange(4, 5)])])[:, None, :]   # w: [3, 1, 8]
    return Wrap(m, ["inputs_embeds", "position_ids"], logits, use_cache=False), (rnd(1, 8, 64), pos), ["inputs_embeds", "position_ids"]


# ---- diffusion and video ----

@arch("flux", modality="image diffusion transformer", route="none", tokenizer="T5 (Unigram) + CLIP (BPE) text encoders", dynamic=None,
      needs="MMDiT double-stream blocks (joint attention over text + image tokens) + single-stream blocks, 3-axis RoPE from position ids, AdaLN-Zero modulation, guidance embedding")
def _():
    import diffusers as D
    torch.manual_seed(0)
    m = D.FluxTransformer2DModel(patch_size=1, in_channels=16, num_layers=1, num_single_layers=1, attention_head_dim=16, num_attention_heads=2,
                                 joint_attention_dim=32, pooled_projection_dim=32, guidance_embeds=True, axes_dims_rope=[4, 6, 6]).eval()
    img_ids = torch.stack(torch.meshgrid(torch.zeros(1), torch.arange(4.0), torch.arange(4.0), indexing="ij"), -1).reshape(16, 3)
    txt_ids = torch.zeros(6, 3)
    args = (rnd(1, 16, 16), rnd(1, 6, 32, seed=3), rnd(1, 32, seed=4), torch.tensor([0.5]), img_ids, txt_ids, torch.tensor([3.5]))
    names = ["hidden_states", "encoder_hidden_states", "pooled_projections", "timestep", "img_ids", "txt_ids", "guidance"]
    return Wrap(m, names, lambda o: o.sample, return_dict=True), args, names


@arch("sd_unet", modality="image diffusion UNet", route="builder (StableDiffusion: SD 1.x diffusers directories)", tokenizer="CLIP (BPE)", dynamic=None,
      needs="ResNet blocks with GroupNorm, cross-attention transformer blocks, nearest 2x upsampling (Resize), timestep embedding")
def _():
    import diffusers as D
    torch.manual_seed(0)
    m = D.UNet2DConditionModel(sample_size=8, in_channels=4, out_channels=4, layers_per_block=1, block_out_channels=(32, 64),
                               down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                               cross_attention_dim=32, attention_head_dim=8, norm_num_groups=8).eval()
    args = (rnd(1, 4, 8, 8), torch.tensor([500.0]), rnd(1, 6, 32, seed=3))
    names = ["sample", "timestep", "encoder_hidden_states"]
    return Wrap(m, names, lambda o: o.sample, return_dict=True), args, names


@arch("sd3", modality="image diffusion transformer", route="none (SD 1.x UNet only: StableDiffusion)", tokenizer="CLIP x2 (BPE) + T5 (Unigram)", dynamic=None,
      needs="MMDiT joint blocks, Conv2d patchify, sinusoidal timestep + pooled text embedding, AdaLN, QK RMSNorm (3.5)")
def _():
    import diffusers as D
    torch.manual_seed(0)
    m = D.SD3Transformer2DModel(sample_size=8, patch_size=2, in_channels=4, num_layers=2, attention_head_dim=16, num_attention_heads=2,
                                joint_attention_dim=32, caption_projection_dim=32, pooled_projection_dim=32, out_channels=4, pos_embed_max_size=16,
                                qk_norm="rms_norm").eval()
    args = (rnd(1, 4, 8, 8), rnd(1, 6, 32, seed=3), rnd(1, 32, seed=4), torch.tensor([500.0]))
    names = ["hidden_states", "encoder_hidden_states", "pooled_projections", "timestep"]
    return Wrap(m, names, lambda o: o.sample, return_dict=True), args, names


@arch("wan_vae", modality="video VAE", route="none", tokenizer="none (video frames)", dynamic=None,
      needs="causal Conv3d (temporal padding), RMS norm over channels, spatial up/down-sampling, temporal feature cache when decoding chunk by chunk")
def _():
    import diffusers as D
    torch.manual_seed(0)
    m = D.AutoencoderKLWan(base_dim=8, z_dim=4, dim_mult=[1, 2], num_res_blocks=1, attn_scales=[], temperal_downsample=[True]).eval()
    return Wrap(m, ["sample"], lambda o: o.sample, return_dict=True), (rnd(1, 3, 5, 16, 16),), ["sample"]


@arch("wan_dit", modality="video diffusion transformer", route="none", tokenizer="UMT5 (Unigram)", dynamic=None,
      needs="Conv3d patchify, 3D RoPE (frames, height, width), cross-attention to text, AdaLN modulation")
def _():
    import diffusers as D
    torch.manual_seed(0)
    m = D.WanTransformer3DModel(patch_size=(1, 2, 2), num_attention_heads=2, attention_head_dim=16, in_channels=4, out_channels=4, text_dim=32,
                                freq_dim=32, ffn_dim=64, num_layers=1, rope_max_seq_len=32).eval()
    args = (rnd(1, 4, 2, 8, 8), torch.tensor([500]), rnd(1, 6, 32, seed=3))
    names = ["hidden_states", "timestep", "encoder_hidden_states"]
    return Wrap(m, names, lambda o: o.sample, return_dict=True), args, names


# ---- tokenizers: tokenizer.json of public checkpoints (a few MB each; no gated repository), and the ids Hugging Face tokenizers gives ----

TOKENIZERS = {
    "bert": ("google-bert/bert-base-uncased", "WordPiece"),
    "t5": ("google-t5/t5-small", "Unigram (SentencePiece)"),
    "whisper": ("openai/whisper-tiny", "BPE byte-level (GPT-2)"),
    "qwen2_5_vl": ("Qwen/Qwen2.5-VL-3B-Instruct", "BPE byte-level (Qwen2)"),
    "deepseek_v3": ("deepseek-ai/DeepSeek-V3", "BPE byte-level (DeepSeek pre-tokenizer sequence)"),
    "gemma3": ("unsloth/gemma-3-270m-it", "BPE SentencePiece with byte fallback"),
    "gpt_oss": ("openai/gpt-oss-20b", "BPE byte-level (o200k)"),
    "llama4": ("unsloth/Llama-4-Scout-17B-16E-Instruct", "BPE byte-level (tiktoken-style, Llama 4)"),
    "modernbert": ("answerdotai/ModernBERT-base", "BPE byte-level (OLMo)"),
    "lfm2": ("LiquidAI/LFM2-350M", "BPE byte-level (LFM2)"),
    "mamba2": ("EleutherAI/gpt-neox-20b", "BPE byte-level (GPT-NeoX)"),
    "siglip": ("google/siglip-base-patch16-224", "Unigram (SentencePiece, SigLIP text tower)"),
    "flux_clip": ("openai/clip-vit-large-patch14", "BPE (CLIP, lower-cased, </w>)"),
}
TEXTS = ["Hello world", "The quick brown fox jumps over the lazy dog.", "  leading spaces and\ttabs\nnewlines",
         "Ünïcödé façade naïve café", "数字 1234567 and 3.14159", "emoji 🙂🚀 and CJK 日本語のテキスト", "don't, won't; it's A.I.!",
         "def f(x):\n    return x**2  # code"]


def tokenizers_(out):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    d = os.path.join(out, "tokenizers")
    os.makedirs(d, exist_ok=True)
    for name, (repo, kind) in TOKENIZERS.items():
        e = dict(repo=repo, kind=kind)
        try:
            f = hf_hub_download(repo, "tokenizer.json", cache_dir=os.path.join(d, ".cache"))
            os.makedirs(os.path.join(d, name), exist_ok=True)
            dst = os.path.join(d, name, "tokenizer.json")
            if not os.path.exists(dst):
                os.symlink(os.path.realpath(f), dst)
            t = Tokenizer.from_file(dst)
            j = json.load(open(dst))
            mj = j["model"]   # (older files have no "type": a list of [piece, score] is Unigram, a continuing-subword prefix WordPiece)
            e["model"] = mj.get("type") or ("Unigram" if isinstance(mj.get("vocab"), list) else "WordPiece" if "continuing_subword_prefix" in mj else "BPE")
            e["cases"] = [dict(text=x, ids=t.encode(x, add_special_tokens=False).ids) for x in TEXTS]
        except Exception as ex:
            e["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
        json.dump(e, open(os.path.join(d, name + ".json"), "w"), indent=1)
        print(f"tokenizer {name}: {e.get('model', e.get('error'))}", flush=True)


# ---- the export ----

def op_histogram(path):
    import onnx
    m = onnx.load(path, load_external_data=False)
    h = {}
    def walk(g):
        for n in g.node:
            k = (n.domain + "::" if n.domain not in ("", "ai.onnx") else "") + n.op_type
            h[k] = h.get(k, 0) + 1
            for a in n.attribute:
                if a.type == onnx.AttributeProto.GRAPH:
                    walk(a.g)
                for sg in a.graphs:
                    walk(sg)
    walk(m.graph)
    fn = {f.name for f in m.functions}
    return dict(sorted(h.items())), sorted(fn), [i.name for i in m.graph.input], [o.name for o in m.graph.output], m.opset_import[0].version


def brief(e):
    """the innermost cause of an exporter's error, first line (the outer ones say which of the exporter's steps failed)"""
    import re
    chain = [e]
    while chain[-1].__cause__ is not None and len(chain) < 10:
        chain.append(chain[-1].__cause__)
    txt = re.sub(r"\x1b\[[0-9;]*m", "", str(chain[-1]))
    lines = [l.strip() for l in txt.splitlines() if l.strip()]
    if "## Exception summary" in txt:
        lines = [l for l in txt.split("## Exception summary", 1)[1].splitlines() if l.strip()]
    return f"{type(chain[-1]).__name__}: {lines[0][:400] if lines else ''}"


@contextlib.contextmanager
def quiet():
    """the exporters' output (the legacy one prints whole graphs from C++ when it fails) to /dev/null, at the level of the file descriptors"""
    sys.stdout.flush(), sys.stderr.flush()
    saved = os.dup(1), os.dup(2)
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1), os.dup2(null, 2)
    try:
        yield
    finally:
        sys.stdout.flush(), sys.stderr.flush()
        os.dup2(saved[0], 1), os.dup2(saved[1], 2)
        for f in (null, *saved):
            os.close(f)


def export(model, args, path, names, dyn=None):
    """dynamo first; the legacy exporter when it fails. Returns (exporter, error of dynamo or None)"""
    err = None
    try:
        kw = {}
        if dyn:
            kw["dynamic_shapes"] = (tuple({k: torch.export.Dim.DYNAMIC for k in dyn[n]} if n in dyn else None for n in names),)   # forward(*xs)
        with quiet():
            p = torch.onnx.export(model, args, None, dynamo=True, input_names=names, opset_version=21, **kw)
            p.save(path, external_data=False)
        return "dynamo", None
    except Exception as e:
        err = brief(e)
    try:
        kw = {}
        if dyn:
            kw["dynamic_axes"] = {k: {a: nm for a, nm in v.items()} for k, v in dyn.items()}
        with quiet():
            torch.onnx.export(model, args, path, dynamo=False, input_names=names, opset_version=18, **kw)
        return "legacy", err
    except Exception as e:
        raise RuntimeError(f"dynamo: {err}; legacy: {brief(e)}")


def ort_check(path, feeds, ref):
    try:
        import onnxruntime as ort
        s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        names = [i.name for i in s.get_inputs()]
        got = s.run(None, {k: v for k, v in feeds.items() if k in names})
        return max(rel_err(r, g) for r, g in zip(ref, got))
    except Exception as e:
        return f"{type(e).__name__}: {str(e).strip().splitlines()[0][:200] if str(e).strip() else ''}"


def rel_err(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b)) / max(1e-6, float(np.max(np.abs(a)))))


def main():
    out = sys.argv[1]
    which = sys.argv[2:] or list(ARCHS) + ["--tokenizers"]
    if "--tokenizers" in which:
        which.remove("--tokenizers")
        tokenizers_(out)
    global SEQ
    for name in which:
        base, _, n = name.partition("@")   # rwkv7@256: the same architecture over 256 tokens (static shapes only)
        a = dict(ARCHS[base], dynamic=None) if n else ARCHS[base]
        SEQ = int(n) if n else 8
        d = os.path.join(out, name)
        os.makedirs(d, exist_ok=True)
        meta = {k: v for k, v in a.items() if k not in ("build",)}
        meta["arch"] = name
        meta["seq"] = SEQ
        t0 = time.time()
        try:
            model, args, names = a["build"]()
            ref = model(*args)
            ref = [r.detach().numpy() for r in ref]
            t1 = time.perf_counter()
            for _ in range(3):
                model(*args)
            meta["torch_ms"] = round((time.perf_counter() - t1) / 3 * 1e3, 2)   # (CPU, OMP_NUM_THREADS threads, after a warm-up)
            meta["params"] = sum(p.numel() for p in model.parameters())
        except Exception as e:
            meta["build_error"] = f"{type(e).__name__}: {str(e)[:400]}"
            traceback.print_exc()
            json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
            print(f"{name}: build failed: {meta['build_error']}")
            continue
        inner = getattr(model, "m", None)
        if hasattr(inner, "save_pretrained") and hasattr(inner, "config") and hasattr(inner.config, "model_type"):
            try:   # the checkpoint for the model_type route (models\load() in skein-std)
                with quiet():
                    inner.save_pretrained(os.path.join(d, "hf"))
            except Exception as e:
                meta["save_error"] = f"{type(e).__name__}: {str(e)[:200]}"
        feeds = {n: x.numpy() for n, x in zip(names, args)}
        np.savez(os.path.join(d, "io.npz"), **feeds, **{f"out{i}": r for i, r in enumerate(ref)})
        meta["inputs"] = {n: [list(x.shape), str(x.dtype)] for n, x in feeds.items()}
        meta["outputs"] = [list(r.shape) for r in ref]
        if a.get("dynamic") and not n:   # the dynamic export is checked at another length too (io_alt.npz: the inputs over 13 tokens, where SEQ sets them)
            SEQ = 13
            _, args2, _ = a["build"]()
            SEQ = 8
            if any(x.shape != y.shape for x, y in zip(args, args2)):
                ref2 = [r.detach().numpy() for r in model(*args2)]
                np.savez(os.path.join(d, "io_alt.npz"), **{k: x.numpy() for k, x in zip(names, args2)}, **{f"out{i}": r for i, r in enumerate(ref2)})
        if os.environ.get("COMPAT_IO_ONLY"):   # (only the inputs and outputs written again: the exports kept)
            json.dump({**json.load(open(os.path.join(d, "meta.json"))), **{k: meta[k] for k in ("inputs", "outputs", "torch_ms") if k in meta}} if os.path.exists(os.path.join(d, "meta.json")) else meta,
                      open(os.path.join(d, "meta.json"), "w"), indent=1)
            print(f"{name}: io only", flush=True)
            continue
        for tag, dyn in (("model", None), ("model_dyn", a.get("dynamic"))):
            if tag == "model_dyn" and not dyn:
                continue
            p = os.path.join(d, tag + ".onnx")
            if os.path.exists(p):
                os.remove(p)
            try:
                ex, derr = export(model, args, p, names, dyn)
                ops, fns, ins, outs, opset = op_histogram(p)
                meta[tag] = dict(exporter=ex, dynamo_error=derr, ops=ops, functions=fns, onnx_inputs=ins, opset=opset,
                                 ort_rel_err=ort_check(p, feeds, ref))
            except Exception as e:
                meta[tag] = dict(export_error=str(e)[:800])
        meta["export_seconds"] = round(time.time() - t0, 1)
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
        s = meta.get("model", {})
        print(f"{name}: {s.get('exporter', 'FAILED')} ops={len(s.get('ops', {}))} ort={s.get('ort_rel_err')} {s.get('export_error', '')[:200]}", flush=True)


if __name__ == "__main__":
    main()
