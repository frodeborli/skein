<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\TensorAggregate;
use Skein\{BroadcastTo, Cast, Expression, Scan};

/**
 * An LSTM over a sequence x [T, B, I] (torch.nn.LSTM, one layer, sequence first), from the state h0, c0 ([B, H] each; zeros when null): a Scan
 * of LstmCell over T, so the step is compiled once. The object is the outputs [T, B, H] (->output); ->hidden and ->cell the last state.
 */
final class Lstm extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'output';

    /** the outputs, h of every step [T, B, H] (this object) */
    public readonly Expression $output;
    /** the last hidden state */
    public readonly Expression $hidden;
    /** the last cell state */
    public readonly Expression $cell;

    public function __construct(TensorAggregate $x, array $p, ?TensorAggregate $h0 = null, ?TensorAggregate $c0 = null)
    {
        [$t, $b] = $x->getShape()->toArray();
        $hs = $p['weight_hh']->shape->toArray()[1];
        $zero = static fn() => new BroadcastTo(new Cast(0.0, $x->getDType()), [$b, $hs]);
        $scan = new Scan(static function (array $s, callable $row) use ($x, $p) {
            $cell = new LstmCell($row($x), $s['h'], $s['c'], $p);
            return [['h' => $cell->hidden, 'c' => $cell->cell], ['y' => $cell]];
        }, ['h' => $h0 ?? $zero(), 'c' => $c0 ?? $zero()], $t);
        parent::__construct($scan->values['y']);
        unset($this->output);   /* (itself: ItselfAs) */
        $this->hidden = $scan->carries['h'];
        $this->cell = $scan->carries['c'];
    }
}
