<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Sigmoid, Slice, Tanh};

/**
 * One step of a GRU (torch.nn.GRU's cell): x [B, I], h [B, H]; $p: weight_ih [3H, I], weight_hh [3H, H], bias_ih and bias_hh [3H] (optional), the
 * gates in torch's order (reset, update, new; the reset gate scales the hidden part of the new gate, its bias included). The next h.
 */
final class GruCell extends Expression
{
    public function __construct(Tensor|Expression $x, Tensor|Expression $h, array $p)
    {
        $a = new Affine($x, $p['weight_ih'], $p['bias_ih'] ?? null);
        $b = new Affine($h, $p['weight_hh'], $p['bias_hh'] ?? null);
        $hs = $h->shape->toArray()[1];
        $part = static fn(Expression $z, int $k) => new Slice($z, [[null, null], [$k * $hs, ($k + 1) * $hs]]);
        $r = new Sigmoid($part($a, 0) + $part($b, 0));
        $u = new Sigmoid($part($a, 1) + $part($b, 1));
        $n = new Tanh($part($a, 2) + $r * $part($b, 2));
        parent::__construct((1.0 - $u) * $n + $u * $h);
    }
}
