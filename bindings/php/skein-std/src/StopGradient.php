<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein;

use Buffers\Tensor;

/** $x with no gradient through it (JAX's lax.stop_gradient, torch's detach()): a CustomVjp with an empty backward function */
final class StopGradient extends Expression
{
    public function __construct(Tensor|Expression $x)
    {
        parent::__construct(new CustomVjp(static fn(array $a) => $a['x'] + 0, static fn() => [], ['x' => $x]));
    }
}
