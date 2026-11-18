<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** torch's selu: 1.0507009873554805 elu(x, 1.6732632423543772) */
final class Selu extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new Elu($x, 1.6732632423543772) * 1.0507009873554805);
    }
}
