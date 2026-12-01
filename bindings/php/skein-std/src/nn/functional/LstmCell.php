<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\TensorAggregate;
use Skein\{Expression, Sigmoid, Slice, Tanh};

/**
 * One step of an LSTM (torch.nn.LSTM's cell): x [B, I], the state h, c ([B, H] each); $p: weight_ih [4H, I], weight_hh [4H, H], bias_ih and
 * bias_hh [4H] (optional), the gates in torch's order (input, forget, cell, output). The object is the next hidden state (->hidden); ->cell the next cell state.
 */
final class LstmCell extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'hidden';

    /** the next hidden state (this object) */
    public readonly Expression $hidden;
    /** the next cell state */
    public readonly Expression $cell;

    public function __construct(TensorAggregate $x, TensorAggregate $h, TensorAggregate $c, array $p)
    {
        $z = new Affine($x, $p['weight_ih'], $p['bias_ih'] ?? null) + new Affine($h, $p['weight_hh'], $p['bias_hh'] ?? null);
        $hs = $h->getShape()->toArray()[1];
        $gate = static fn(int $k) => new Slice($z, [[null, null], [$k * $hs, ($k + 1) * $hs]]);
        $this->cell = new Sigmoid($gate(1)) * $c + new Sigmoid($gate(0)) * new Tanh($gate(2));
        parent::__construct(new Sigmoid($gate(3)) * new Tanh($this->cell));
        unset($this->hidden);   /* (itself: ItselfAs) */
    }
}
