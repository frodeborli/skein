<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Gelu, Maximum, Silu};

/** a two-layer MLP: affine, activation ('gelu', 'gelu_tanh', 'relu', 'silu'), affine; $p: fc1.weight, fc1.bias, fc2.weight, fc2.bias (biases optional) */
final class Mlp extends Expression
{
    public function __construct(Tensor|Expression $x, array $p, string $activation = 'gelu')
    {
        $h = new Affine($x, $p['fc1.weight'], $p['fc1.bias'] ?? null);
        $h = match ($activation) {
            'gelu' => new Gelu($h), 'gelu_tanh' => new Gelu($h, true), 'silu' => new Silu($h), 'relu' => new Maximum($h, 0.0),
            default => throw new \ValueError("Mlp: no activation '$activation'"),
        };
        parent::__construct(new Affine($h, $p['fc2.weight'], $p['fc2.bias'] ?? null));
    }
}
