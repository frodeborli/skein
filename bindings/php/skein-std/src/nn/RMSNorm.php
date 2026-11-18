<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Parameter};

/** torch.nn.RMSNorm over the last axis of $input (default a hole 'x'): weight [dim] (ones); $eps null: the dtype's machine epsilon, as PyTorch's */
final class RMSNorm extends Expression
{
    public readonly Parameter $weight;

    public function __construct(int $dim, Expression|Tensor|string|null $input = null, public readonly ?float $eps = null, ?string $name = null)
    {
        $this->weight = new Parameter(init\constant([$dim], 1.0), $name === null ? null : "$name.weight");
        $in = $input ?? 'x';
        $dt = is_string($in) ? null : $in->dtype;
        $e = $eps ?? match ($dt) { \Buffers\DType::Float64 => 2.220446049250313e-16, \Buffers\DType::Float16 => 0.0009765625, \Buffers\DType::BFloat16 => 0.0078125, default => 1.1920928955078125e-7 };
        parent::__construct($in, new \Skein\RmsNorm(null, $this->weight, $e));
    }
}
