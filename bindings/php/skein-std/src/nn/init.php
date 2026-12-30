<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * Parameter initialisation (torch.nn.init's formulas; the numbers from Philox, Skein\train\Rng: the same tensors on every machine for one seed and
 * offset, not PyTorch's own numbers). Each returns a host Tensor and moves $rng's offset past the numbers it took ($rng null: Rng::default(),
 * the library's generator: Skein\seed()).
 */

namespace Skein\nn\init;

use Buffers\{Buffer, DType, Tensor};
use Skein\train\Rng;
use Skein\{BroadcastTo, Cast, RandomNormal, RandomUniform};

/** [fan_in, fan_out] of a weight of $shape: [out, in, ...receptive field] (torch's _calculate_fan_in_and_fan_out) */
function fans(array $shape): array
{
    if (count($shape) < 2) throw new \ValueError('fans(): a weight of 2 or more dimensions');
    $rf = (int)array_product(array_slice($shape, 2));
    return [$shape[1] * $rf, $shape[0] * $rf];
}

/** torch.nn.init.calculate_gain */
function gain(string $nonlinearity, ?float $param = null): float
{
    return match ($nonlinearity) {
        'linear', 'conv1d', 'conv2d', 'conv3d', 'sigmoid' => 1.0,
        'tanh' => 5.0 / 3.0,
        'relu' => sqrt(2.0),
        'leaky_relu' => sqrt(2.0 / (1.0 + ($param ?? 0.01) ** 2)),
        'selu' => 3.0 / 4.0,
        default => throw new \ValueError("gain(): no nonlinearity '$nonlinearity'"),
    };
}

/** the project that makes parameters' first values: the CPU, as PyTorch's (a Parameter is moved to its device when a Trainer or a model takes it: the numbers
 * are made on the host and read back to it anyway, and a plan of the host's memory is kept for the next call of the same shape: Project::default() puts a
 * graph this small on a GPU, whose plan goes with its graph), the default project where ggml has no CPU device */
function project(): \Skein\Project
{
    static $p = null;
    return $p ??= in_array('ggml-cpu:0', \Skein\backends()['ggml'] ?? [], true) ? new \Skein\Project(['ggml:ggml-cpu:0', 'reference:cpu']) : \Skein\Project::default();
}

/** $e computed by project() (a host tensor back) */
function compute(\Skein\Expression $e, array $inputs = []): Tensor
{
    return project()->compute(new \Skein\Graph([$e]), $inputs)[0]->to(\Buffers\CpuDevice::get());
}

/** the Philox seed and counter offset as the graph's inputs, with their values: the graph of one shape is the same for every call (a plan made once), not one per offset */
function counter(Rng $rng): array
{
    return [[new \Skein\Input('seed', DType::Int64, []), new \Skein\Input('offset', DType::Int64, [])],
            ['seed' => Tensor::fromArray($rng->seed, DType::Int64), 'offset' => Tensor::fromArray($rng->offset, DType::Int64)]];
}

function uniform(array $shape, ?Rng $rng = null, float $a = 0.0, float $b = 1.0, DType $dtype = DType::Float32): Tensor
{
    $rng ??= Rng::default();   // (none given: the library's generator, Skein\seed())
    // (drawn flat, in a length that tensors of nearby sizes share, so a model's many weights are a few plans, not one each: the numbers of the first
    // $n elements are those of any longer draw from the same counter)
    $n = (int)array_product($shape);
    $m = $n > (1 << 22) || $n < 1 ? $n : 1 << (int)ceil(log($n, 2));
    [[$seed, $offset], $in] = counter($rng);
    $t = compute(new RandomUniform($seed, $offset, [$m], $a, $b, $dtype), $in);
    $rng->offset += \Skein\random_blocks($shape);
    if ($m === $n) return $t->reshape($shape);
    $bytes = $t->buffer->toString();
    return Buffer::fromString(substr($bytes, 0, intdiv(strlen($bytes), $m) * $n))->view($dtype, $shape);
}

function normal(array $shape, ?Rng $rng = null, float $mean = 0.0, float $std = 1.0, DType $dtype = DType::Float32): Tensor
{
    $rng ??= Rng::default();   // (none given: the library's generator, Skein\seed())
    // (the uniforms are exact on every backend, so they are computed where it is fastest; the transform's log and cos are rounded the same way
    // on every machine only by the reference backend: one seed, the same normals everywhere)
    [[$seed, $offset], $in] = counter($rng);
    $u = compute(new RandomUniform($seed, $offset, [2, (int)array_product($shape)]), $in);
    $t = \Skein\internal\reference()->compute(new \Skein\Graph([RandomNormal::transform($u, $shape, $mean, $std, $dtype)]))[0];
    $rng->offset += \Skein\random_blocks($shape, 2);
    return $t;
}

/** xavier_uniform_: U(-a, a), a = gain sqrt(6 / (fan_in + fan_out)) */
function xavier_uniform(array $shape, ?Rng $rng = null, float $gain = 1.0, DType $dtype = DType::Float32): Tensor
{
    [$fi, $fo] = fans($shape);
    $a = $gain * sqrt(6.0 / ($fi + $fo));
    return uniform($shape, $rng, -$a, $a, $dtype);
}

/** xavier_normal_: N(0, std), std = gain sqrt(2 / (fan_in + fan_out)) */
function xavier_normal(array $shape, ?Rng $rng = null, float $gain = 1.0, DType $dtype = DType::Float32): Tensor
{
    [$fi, $fo] = fans($shape);
    return normal($shape, $rng, 0.0, $gain * sqrt(2.0 / ($fi + $fo)), $dtype);
}

/** kaiming_uniform_: U(-b, b), b = gain(nonlinearity, a) sqrt(3 / fan) (fan_in or fan_out) */
function kaiming_uniform(array $shape, ?Rng $rng = null, float $a = 0.0, string $mode = 'fan_in', string $nonlinearity = 'leaky_relu', DType $dtype = DType::Float32): Tensor
{
    [$fi, $fo] = fans($shape);
    $b = gain($nonlinearity, $a) * sqrt(3.0 / ($mode === 'fan_in' ? $fi : $fo));
    return uniform($shape, $rng, -$b, $b, $dtype);
}

/** kaiming_normal_: N(0, std), std = gain(nonlinearity, a) / sqrt(fan) */
function kaiming_normal(array $shape, ?Rng $rng = null, float $a = 0.0, string $mode = 'fan_in', string $nonlinearity = 'leaky_relu', DType $dtype = DType::Float32): Tensor
{
    [$fi, $fo] = fans($shape);
    return normal($shape, $rng, 0.0, gain($nonlinearity, $a) / sqrt($mode === 'fan_in' ? $fi : $fo), $dtype);
}

/** torch.nn.Linear's starting values (the layer is Linear, the operation functional\Affine): weight kaiming_uniform(a = sqrt(5)) (U(-1/sqrt(in), 1/sqrt(in))), bias U(-1/sqrt(in), 1/sqrt(in)): [weight, bias] */
function linear_weights(int $in, int $out, ?Rng $rng = null, bool $bias = true, DType $dtype = DType::Float32): array
{
    $w = kaiming_uniform([$out, $in], $rng, sqrt(5.0), 'fan_in', 'leaky_relu', $dtype);
    $bound = 1.0 / sqrt($in);
    return [$w, $bias ? uniform([$out], $rng, -$bound, $bound, $dtype) : null];
}

/** a tensor of $shape filled with $value (torch.nn.init.constant_) */
function constant(array $shape, float $value, DType $dtype = DType::Float32): Tensor
{
    return compute(new Cast(new BroadcastTo($value, $shape), $dtype));
}

/** torch.nn.Conv2d's default: weight [out, in, kh, kw] kaiming_uniform(a = sqrt(5)), bias [out] U(-1/sqrt(fan_in), 1/sqrt(fan_in)): [weight, bias] */
function conv2d_weights(int $in, int $out, array|int $kernel, ?Rng $rng = null, bool $bias = true, DType $dtype = DType::Float32): array
{
    [$kh, $kw] = is_array($kernel) ? $kernel : [$kernel, $kernel];
    $w = kaiming_uniform([$out, $in, $kh, $kw], $rng, sqrt(5.0), 'fan_in', 'leaky_relu', $dtype);
    $bound = 1.0 / sqrt($in * $kh * $kw);
    return [$w, $bias ? uniform([$out], $rng, -$bound, $bound, $dtype) : null];
}

/** torch.nn.BatchNorm's start: [weight (ones), bias (zeros), running mean (zeros), running variance (ones)], [$channels] each */
function batch_norm_weights(int $channels, DType $dtype = DType::Float32): array
{
    return [constant([$channels], 1.0, $dtype), constant([$channels], 0.0, $dtype), constant([$channels], 0.0, $dtype), constant([$channels], 1.0, $dtype)];
}

/** torch.nn.Conv1d's start: [weight [out, in, k] (kaiming_uniform, a = sqrt(5)), bias [out] (U(-1/sqrt(in k), 1/sqrt(in k)), or null)] */
function conv1d_weights(int $in, int $out, int $kernel, ?Rng $rng = null, bool $bias = true, DType $dtype = DType::Float32): array
{
    $w = kaiming_uniform([$out, $in, $kernel], $rng, sqrt(5.0), 'fan_in', 'leaky_relu', $dtype);
    $bound = 1.0 / sqrt($in * $kernel);
    return [$w, $bias ? uniform([$out], $rng, -$bound, $bound, $dtype) : null];
}

/** torch.nn.ConvTranspose2d's start: [weight [in, out, kh, kw] (kaiming_uniform, a = sqrt(5): its fan_in is out kh kw, as PyTorch's), bias [out]
 * (U(-1/sqrt(out kh kw), ...)), or null] */
function conv_transpose2d_weights(int $in, int $out, array|int $kernel, ?Rng $rng = null, bool $bias = true, DType $dtype = DType::Float32): array
{
    [$kh, $kw] = is_array($kernel) ? $kernel : [$kernel, $kernel];
    $w = kaiming_uniform([$in, $out, $kh, $kw], $rng, sqrt(5.0), 'fan_in', 'leaky_relu', $dtype);
    $bound = 1.0 / sqrt($out * $kh * $kw);
    return [$w, $bias ? uniform([$out], $rng, -$bound, $bound, $dtype) : null];
}
