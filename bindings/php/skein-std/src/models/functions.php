<?php
namespace Skein\models;

use Buffers\DType;
use Skein\safetensors\Weights;

/** the text configuration of a model directory: config.json, or its "text_config" for the multimodal wrappers */
function config(string $dir): array
{
    $c = json_decode(file_get_contents("$dir/config.json"), true, 512, JSON_THROW_ON_ERROR);
    return ($c['text_config'] ?? []) + $c + ['model_type' => $c['text_config']['model_type'] ?? $c['model_type'] ?? null];
}

/** a Llama-family model from its weights and configuration */
function llama(Weights $weights, array $config, DType $dtype = DType::Float32): Llama
{
    return new Llama($weights, $config, $dtype);
}

/** a Qwen3.5 (text) model from its weights and configuration */
function qwen3_5(Weights $weights, array $config, DType $dtype = DType::Float32): Qwen3_5
{
    return new Qwen3_5($weights, $config, $dtype);
}

/** copies the elements of $src into the existing tensor $dst (equal shape and dtype; either may be in device memory when the onnxruntime extension is loaded) */
function copy_into(\Buffers\Tensor $dst, \Buffers\Tensor $src): void
{
    if (function_exists('Skein\\onnx\\copy_into')) {
        \Skein\onnx\copy_into($dst, $src);
        return;
    }
    \Skein\contiguous($src)->computeInto($dst);
}

/**
 * The model of a model directory (config.json and safetensors), or of a GGUF file (llama, qwen2, qwen3, qwen3moe, gemma3, qwen35: Skein\gguf\Weights): dispatches on "model_type". Text only:
 * the vision tower of a multimodal checkpoint is ignored.
 *
 * @param DType $dtype the compute dtype: weights of other dtypes are cast (and the cast folded away by the backend where it can). A GGUF model keeps its key/value caches in
 *        Float16 whatever the compute dtype (llama.cpp's definition: Float32 activations, the default, and Float16 caches)
 * @param string $numerics a GGUF model's products: "auto" (the default: per device: llama.cpp's under the priority 'fastest' where the device has integer products of quantised activations, else exact),
 *        "exact" (the activation as it is) or "llama.cpp" (quantised to Q8_1 as llama.cpp's integer products do: CausalLM::__construct). Safetensors
 *        models: "exact", "mixed" or "auto": their 4-bit (compressed-tensors) products take a Q8_1 activation under 'mixed', which ggml-cuda and
 *        ggml-cpu run as llama.cpp's integer products of the weight's blocks; 'auto' resolves to that under the priority 'fastest' on those devices, and to
 *        exact elsewhere; every other product is exact under all three
 * @param ?Weights $weights a model directory's weights read through another Weights (Skein\train\Parameters: the parameters as inputs, for training)
 */
function load(string $dir, DType $dtype = DType::Float32, string $numerics = 'auto', ?Weights $weights = null): CausalLM
{
    if (is_file($dir) && str_ends_with(strtolower($dir), '.gguf')) {   /* a GGUF file: its tensors under the Hugging Face names, its metadata as the configuration */
        $weights = new \Skein\gguf\Weights($dir);
        $m = match ($weights->arch) {
            'gemma3' => new Gemma3($weights, $weights->config(), $dtype, cacheDtype: DType::Float16, numerics: $numerics),
            'qwen3moe' => new Qwen3Moe($weights, $weights->config(), $dtype, cacheDtype: DType::Float16, numerics: $numerics),
            'qwen35' => new Qwen3_5($weights, $weights->config(), $dtype, 'model.', cacheDtype: DType::Float16, numerics: $numerics),
            default => new Llama($weights, $weights->config(), $dtype, cacheDtype: DType::Float16, numerics: $numerics),
        };
        $m->cacheLayout = 'positions';   // llama.cpp's layout of the caches (ggml fuses the rope with the cache write)
        return $m;
    }
    if ($numerics === 'llama.cpp') throw new \ValueError("numerics 'llama.cpp' is for GGUF files; a model directory is 'exact', 'mixed' or 'auto' (its 4-bit products: Q8_1 activations under 'mixed')");
    $config = config($dir);
    $weights ??= new Weights($dir);
    $type = $config['model_type'] ?? '';
    return match (true) {
        in_array($type, ['qwen3_5', 'qwen3_5_text'], true) => new Qwen3_5($weights, $config, $dtype, $weights->has('model.language_model.embed_tokens.weight') ? 'model.language_model.' : 'model.', numerics: $numerics),
        in_array($type, ['llama', 'mistral', 'qwen2', 'qwen3', 'smollm3'], true) => new Llama($weights, $config, $dtype, numerics: $numerics),
        default => throw new \RuntimeException("No model builder for the model_type '$type'"),
    };
}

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

/**
 * Llama 3's rotary frequency scaling (transformers' _compute_llama3_parameters) as divisors of the frequencies (a Float32 [dim / 2] Tensor, rope()'s
 * freq_factors, what GGUF files carry as rope_freqs): long wavelengths divided by factor, short ones kept, a smooth blend between.
 */
function llama3_freq_factors(int $dim, float $theta, array $rs): \Buffers\Tensor
{
    $factor = (float)$rs['factor']; $lo = (float)($rs['low_freq_factor'] ?? 1.0); $hi = (float)($rs['high_freq_factor'] ?? 4.0);
    $old = (float)($rs['original_max_position_embeddings'] ?? 8192);
    $out = [];
    for ($i = 0; $i < $dim; $i += 2) {
        $inv = 1.0 / $theta ** ($i / $dim);
        $wl = 2 * M_PI / $inv;
        if ($wl < $old / $hi) $s = $inv;
        elseif ($wl > $old / $lo) $s = $inv / $factor;
        else { $sm = ($old / $wl - $lo) / ($hi - $lo); $s = (1 - $sm) * $inv / $factor + $sm * $inv; }
        $out[] = $inv / $s;
    }
    return \Buffers\Buffer::fromString(pack('g*', ...$out))->view(\Buffers\DType::Float32, [count($out)]);
}

