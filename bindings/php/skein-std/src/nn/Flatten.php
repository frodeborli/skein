<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Reshape};

/** torch.nn.Flatten: the axes of $input (its shape known) from $start on as one ([N, C, H, W] -> [N, C H W]) */
final class Flatten extends Expression
{
    public function __construct(Expression|Tensor $input, public readonly int $start = 1)
    {
        $s = $input->shape->toArray();
        parent::__construct($input, new Reshape(null, [...array_slice($s, 0, $start), (int)array_product(array_slice($s, $start))]));
    }
}
