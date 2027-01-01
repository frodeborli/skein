<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/** Helpers of Skein\models and of its tests and tools, not part of its API: they may change without notice */

namespace Skein\models\internal;

/**
 * the text configuration of a model directory: config.json, or its "text_config" for the multimodal wrappers. tie_word_embeddings is the model's
 * (config.json's top level, as transformers' PreTrainedModel reads self.config: a wrapper's, not its text_config's), else the default of the
 * model_type's configuration class in transformers (5.14), else null
 */
function config(string $dir): array
{
    $c = json_decode(file_get_contents("$dir/config.json"), true, 512, JSON_THROW_ON_ERROR);
    $tie = $c['tie_word_embeddings'] ?? $c['tie_embedding'] ?? TIE_DEFAULTS[$c['model_type'] ?? ''] ?? null;   /* (tie_embedding: LFM2's name, which transformers reads) */
    return ['tie_word_embeddings' => $tie] + ($c['text_config'] ?? []) + $c + ['model_type' => $c['text_config']['model_type'] ?? $c['model_type'] ?? null];
}

/** transformers' default tie_word_embeddings of a configuration class, by its model_type (transformers 5.14.1) */
const TIE_DEFAULTS = ['llama' => false, 'mistral' => false, 'qwen2' => false, 'qwen3' => false, 'qwen3_moe' => false, 'smollm3' => true, 'qwen2_5_vl' => false,
    'qwen3_vl' => false, 'qwen3_5' => false, 'qwen3_5_text' => false, 'qwen3_5_moe' => false, 'gemma' => true, 'gemma2' => true, 'gemma3' => true, 'gemma3_text' => true,
    'gemma4' => true, 'gpt_oss' => false, 'nemotron_h' => false, 'lfm2' => true];

/**
 * Whether $got is greedy decoding as in $want (two runs: another backend, a placement, speculative decoding), given the gaps between the two highest
 * logits of $want at every step ($gaps) and the highest ($tops): equal up to the first difference, and that difference only where the two best
 * logits were within $ulps steps of the logit's dtype (a near-tie: kernels that sum in another order, a batched against a single-row kernel, may round
 * either way there). Returns null when they agree so, else the reason.
 */
function greedy_agrees(array $got, array $want, array $gaps, array $tops, \Buffers\DType $dt, int $ulps = 2): ?string
{
    foreach ($want as $i => $w) {
        if (($got[$i] ?? null) === $w) {
            continue;
        }
        $step = $dt === \Buffers\DType::Float32 ? 1e-4 * \abs($tops[$i]) : 2 ** (floor(log(\max(\abs($tops[$i]), 1e-3), 2)) - ($dt === \Buffers\DType::BFloat16 ? 7 : 10));
        return $gaps[$i] <= $ulps * $step ? null : sprintf('token %d: %d instead of %d where the two best logits are %.5f apart (more than a near-tie of %.5f)', $i, $got[$i] ?? -1, $w, $gaps[$i], $ulps * $step);
    }
    return null;
}
