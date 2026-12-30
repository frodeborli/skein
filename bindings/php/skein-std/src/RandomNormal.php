<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\{DType, Tensor};

/** normal random numbers (Box-Muller over two uniforms per value: sqrt(-2 ln(1 - u1)) cos(2 pi u2)); uses random_blocks($shape, 2) blocks */
final class RandomNormal extends Expression
{
    public function __construct(Tensor|Expression|int $seed, Tensor|Expression|int $offset, array $shape, float $mean = 0.0, float $std = 1.0, DType $dtype = DType::Float32)
    {
        parent::__construct(self::transform(new RandomUniform($seed, $offset, [2, (int)array_product($shape)]), $shape, $mean, $std, $dtype));
    }

    /** the Box-Muller transform of $u (uniforms [2, n]: the numbers of RandomUniform) into normals of $shape */
    public static function transform(Tensor|Expression $u, array $shape, float $mean = 0.0, float $std = 1.0, DType $dtype = DType::Float32): Expression
    {
        $u1 = new Reshape(new Slice($u, [[0, 1]]), $shape);
        $u2 = new Reshape(new Slice($u, [[1, 2]]), $shape);
        $z = new Sqrt(-2.0 * new Log(1.0 - $u1)) * new Cos($u2 * (2.0 * M_PI));
        if ($std != 1.0 || $mean != 0.0) $z = $z * $std + $mean;
        return new Cast($z, $dtype);
    }
}
