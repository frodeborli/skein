<?php // SPDX-License-Identifier: MIT OR Apache-2.0
// Generated from models/llm/qwen3_5.skein by tools/gen-facades.php: do not edit (regenerate).
namespace Skein\Llm;

/**
 * Qwen3.5 / 3.6 (text; round 94): a hybrid of gated delta rule layers (a short causal convolution and a recurrent matrix state per layer)
 * and full attention layers (grouped query heads with an output gate, QK norm, partial rotary embeddings), each followed by a SwiGLU MLP;
 * RMSNorm with the (1 + weight) convention (cfg.norm_offset false: a GGUF file's norms already hold 1 + w). The vision tower and the
 * multi-token-prediction head are not used.
 *
 * decoder(cfg) is the step of continuous batching: b rows, each a sequence in a slot of the state pools, t new tokens per row at
 * positions[r] ..; a row at position 0 starts its recurrent states from zero. The pools are one per layer, in the record `state` (states()):
 * conv.<l> and ssm.<l> of linear attention layer l, k.<l> and v.<l> of full attention layer l.
 * w: the checkpoint's tensors by their Hugging Face names (model.language_model.* or model.*); the host gives vectors (norms, A_log,
 * dt_bias) in Float32 and matrices in the dtype it holds them in. Computes in Float32.
 *
 * The recipe: models/llm/qwen3_5.skein.
 */
final class Qwen3_5 extends \Skein\Llm\CausalRecipe
{
    public const RECIPE = 'llm/qwen3_5.skein';

    /**
     * the state pools of pool sequences of up to cap positions, one per layer by its index: conv.<l> and ssm.<l> of a linear attention layer,
     * k.<l> and v.<l> of a full attention layer (zeros: their dtypes and shapes)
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
     * the model of a config: b rows of t tokens (rows[r] at positions[r] .., in slot slots[r] of the pools; the slots differ) through every layer;
     * the logits of each row's last token [b, vocab], its greedy next token, and the pools with the rows' states written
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
     * (compiler 4, item 1+4) the flat token batch, as llama.skein's flatDecoder: tokens and tpos [1, n]; per sequence positions, slots, last, and
     * starts [s + 1]. The logits of each sequence's last token [s, vocab], its greedy next token, and the pools with every token's states written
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
