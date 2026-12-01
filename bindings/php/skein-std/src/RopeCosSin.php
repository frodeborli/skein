<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/**
 * cos and sin tables of rotary embeddings in the "rotate half" layout: for integer $positions of shape [...] the Float32 tables of shape [..., dim]
 * (the frequencies twice). $invFreq: rope_inv_freq(). The angles are computed in Float32, as transformers does, whatever the dtype of the model.
 * The object is the cos table.
 */
final class RopeCosSin extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'cos';

    /** the cos table (this object) */
    public readonly Expression $cos;
    public readonly Expression $sin;

    public function __construct(Tensor|Expression $positions, Tensor|Expression $invFreq, bool $interleaved = false)
    {
        $p = new Reshape(new Cast($positions, DType::Float32), [...$positions->shape->toArray(), 1]);
        /* [f0, f0, f1, f1 ...] for Rope(..., interleaved: true): the frequencies repeated, then the products (the same values as the products
         * repeated, without a value of one more dimension than the positions have) */
        $emb = $interleaved ? $p * new RepeatInterleave($invFreq, 2, -1) : new Concat([$p * $invFreq, $p * $invFreq], -1);
        parent::__construct(new Cos($emb));
        unset($this->cos);   /* (itself: ItselfAs) */
        $this->sin = new Sin($emb);
    }
}
