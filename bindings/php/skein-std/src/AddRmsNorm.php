<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/**
 * RmsNorm($x + $residual, ...) and the sum itself (the residual stream of a transformer: the sum feeds the next layer, its norm this one), the
 * sum in the dtype of $x. Not an operation: a backend may fuse the add into the norm (ggml-cuda fuses it). The object is the norm.
 */
final class AddRmsNorm extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'norm';

    /** the norm (this object) */
    public readonly Expression $norm;
    /** $x + $residual */
    public readonly Expression $sum;

    public function __construct(Tensor|Expression $x, Tensor|Expression $residual, Tensor|Expression $weight, float $eps = 1e-6, bool $offset = false)
    {
        $this->sum = new Add($x, $residual);
        parent::__construct(new RmsNorm($this->sum, $weight, $eps, $offset));
        unset($this->norm);   /* (itself: ItselfAs) */
    }
}
