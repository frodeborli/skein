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
 * The model of a model directory (config.json and safetensors): dispatches on "model_type". Text only: the vision tower of a multimodal checkpoint is ignored.
 *
 * @param DType $dtype the compute dtype: weights of other dtypes are cast (and the cast folded away by the backend where it can)
 */
function load(string $dir, DType $dtype = DType::Float32): CausalLM
{
    $config = config($dir);
    $weights = new Weights($dir);
    $type = $config['model_type'] ?? '';
    return match (true) {
        in_array($type, ['qwen3_5', 'qwen3_5_text'], true) => new Qwen3_5($weights, $config, $dtype, $weights->has('model.language_model.embed_tokens.weight') ? 'model.language_model.' : 'model.'),
        in_array($type, ['llama', 'mistral', 'qwen2', 'qwen3', 'smollm3'], true) => new Llama($weights, $config, $dtype),
        default => throw new \RuntimeException("No model builder for the model_type '$type'"),
    };
}
