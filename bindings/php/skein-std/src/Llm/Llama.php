<?php // SPDX-License-Identifier: MIT OR Apache-2.0
// Generated from models/llm/llama.skein by tools/gen-facades.php: do not edit (regenerate).
namespace Skein\Llm;

/**
 * The dense decoder-only transformer of the Llama family (archs round 11): RMSNorm, grouped query attention with rotary embeddings (the halves
 * rotated: a Hugging Face checkpoint's layout, and the GGUF files of architectures whose weights llama.cpp does not permute: qwen2, qwen3), a
 * SwiGLU MLP. Llama 2, Mistral, SmolLM2, Qwen2 (biases of the q, k, v projections), Qwen3 (RMSNorm of each head's query and key). Rotary scaling: llama3,
 * linear and yarn (ropeScaled). Not here: sliding windows, mixtures of experts.
 *
 * The step of continuous batching as qwen3_5.skein's: decoder(cfg) takes b rows of t tokens at positions[r] .. in slots[r] of the pools k.<l> and
 * v.<l> (one pair per layer, [pool, cap, kv heads, head dim]); states() makes the pools. w: the checkpoint's tensors by their Hugging Face names;
 * the host gives vectors in Float32 and matrices in the dtype it holds them in. Computes in Float32.
 *
 * The recipe: models/llm/llama.skein.
 */
final class Llama extends \Skein\Llm\CausalRecipe
{
    public const RECIPE = 'llm/llama.skein';

    /**
     * the key and value pools of pool sequences of up to cap positions: k.<l> and v.<l> of layer l (zeros)
     *
     * @param int $cap (int, known when building)
     * @param int $pool (int, known when building)
     * @param mixed $kvDtype (known when building: an int, float, bool, string or DType)
     * @param mixed $stateDtype (known when building: an int, float, bool, string or DType)
     * @return array<string, \Skein\Expression> the result's tensors by name
     */
    public function states(int $cap, int $pool, mixed $kvDtype, mixed $stateDtype): array
    {
        return $this->call('states', [$cap, $pool, $kvDtype, $stateDtype], null)['outputs'];
    }

    /**
     * decoder() of the recipe
     *
     * @param \Buffers\Tensor|\Skein\Expression $tokens i64[b, t]
     * @param \Buffers\Tensor|\Skein\Expression $positions i64[b]
     * @param \Buffers\Tensor|\Skein\Expression $slots i64[b]
     * @param \Buffers\Tensor|\Skein\Expression|array $state (a record: name => Tensor|Expression)
     * @return array<string, \Skein\Expression> the result's tensors by name
     */
    public function decoder(\Buffers\Tensor|\Skein\Expression $tokens, \Buffers\Tensor|\Skein\Expression $positions, \Buffers\Tensor|\Skein\Expression $slots, \Buffers\Tensor|\Skein\Expression|array $state): array
    {
        return $this->call('decoder', [], ['tokens' => $tokens, 'positions' => $positions, 'slots' => $slots, 'state' => $state])['outputs'];
    }

    /**
     * (compiler 4, item 1+4) the flat token batch (vLLM's flat batch, FlashAttention's varlen): tokens and tpos [1, n] every sequence's tokens one
     * after another and each token's position; per sequence (s of them; one of no tokens is padding) positions its first token's position, slots
     * its slot of the pools, starts [s + 1] where its tokens start, last its last token (0 for padding). The logits of each sequence's last token
     * [s, vocab], its greedy next token, and the pools with every token written
     *
     * @param \Buffers\Tensor|\Skein\Expression $tokens i64[o, n]
     * @param \Buffers\Tensor|\Skein\Expression $tpos i64[o, n]
     * @param \Buffers\Tensor|\Skein\Expression $positions i64[s]
     * @param \Buffers\Tensor|\Skein\Expression $slots i64[s]
     * @param \Buffers\Tensor|\Skein\Expression $starts i64[s1]
     * @param \Buffers\Tensor|\Skein\Expression $last i64[s]
     * @param \Buffers\Tensor|\Skein\Expression|array $state (a record: name => Tensor|Expression)
     * @return array<string, \Skein\Expression> the result's tensors by name
     */
    public function flatDecoder(\Buffers\Tensor|\Skein\Expression $tokens, \Buffers\Tensor|\Skein\Expression $tpos, \Buffers\Tensor|\Skein\Expression $positions, \Buffers\Tensor|\Skein\Expression $slots, \Buffers\Tensor|\Skein\Expression $starts, \Buffers\Tensor|\Skein\Expression $last, \Buffers\Tensor|\Skein\Expression|array $state): array
    {
        return $this->call('flatDecoder', [], ['tokens' => $tokens, 'tpos' => $tpos, 'positions' => $positions, 'slots' => $slots, 'starts' => $starts, 'last' => $last, 'state' => $state])['outputs'];
    }
}
