<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

/** torch.stack: the tensors (one shape) joined along a new axis $axis (-(ndim + 1) .. ndim) */
final class Stack extends Expression
{
    public function __construct(array $tensors, int $axis = 0)
    {
        if (!$tensors) throw new \ValueError('Stack: no tensors');
        parent::__construct(new Concat(array_map(static fn($t) => new Unsqueeze($t, $axis), array_values($tensors)), $axis));
    }
}
