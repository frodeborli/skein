<?php
namespace Skein\nn;

use Skein\Expression;

/** torch.nn.Flatten: the axes of $input from $start on as one ([N, C, H, W] -> [N, C H W]) */
final class Flatten extends Expression
{
    public function __construct(Expression $input, public readonly int $start = 1)
    {
        $s = $input->shape->toArray();
        parent::__construct(\Skein\reshape($input, [...array_slice($s, 0, $start), (int)array_product(array_slice($s, $start))]));
    }
}
