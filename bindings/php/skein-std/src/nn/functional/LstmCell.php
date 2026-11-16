<?php
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{Expression, Sigmoid, Slice, Tanh};

/**
 * One step of an LSTM (torch.nn.LSTM's cell): x [B, I], the state h, c ([B, H] each); $p: weight_ih [4H, I], weight_hh [4H, H], bias_ih and
 * bias_hh [4H] (optional), the gates in torch's order (input, forget, cell, output). The object is the next h; ->c the next c.
 */
final class LstmCell extends Expression
{
    /** the next hidden state (this object) */
    public readonly Expression $h;
    /** the next cell state */
    public readonly Expression $c;

    public function __construct(Tensor|Expression $x, Tensor|Expression $h, Tensor|Expression $c, array $p)
    {
        $z = new Affine($x, $p['weight_ih'], $p['bias_ih'] ?? null) + new Affine($h, $p['weight_hh'], $p['bias_hh'] ?? null);
        $hs = $h->shape->toArray()[1];
        $gate = fn(int $k) => new Slice($z, [[null, null], [$k * $hs, ($k + 1) * $hs]]);
        $this->c = new Sigmoid($gate(1)) * $c + new Sigmoid($gate(0)) * new Tanh($gate(2));
        parent::__construct(new Sigmoid($gate(3)) * new Tanh($this->c));
        $this->h = $this;
    }
}
