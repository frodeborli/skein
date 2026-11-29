<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\models;

use Skein\Expression;
use Buffers\Tensor;

/** Qwen3-MoE (Qwen3-30B-A3B ...): the Qwen3 attention of the Llama builder, and a mixture of experts for the MLP (RoutedExperts) */
class Qwen3Moe extends Llama
{
    use RoutedExperts;

    protected function mlp(Tensor|Expression $x, string $p): Expression
    {
        return $this->routedExperts($x, $p);
    }
}
