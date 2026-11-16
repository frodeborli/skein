<?php
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{BroadcastTo, Cast, Expression, Scan};

/**
 * An LSTM over a sequence x [T, B, I] (torch.nn.LSTM, one layer, sequence first), from the state h0, c0 ([B, H] each; zeros when null): a Scan
 * of LstmCell over T, so the step is compiled once. The object is the outputs [T, B, H]; ->h and ->c the last state.
 */
final class Lstm extends Expression
{
    /** the outputs, h of every step [T, B, H] (this object) */
    public readonly Expression $y;
    /** the last hidden state */
    public readonly Expression $h;
    /** the last cell state */
    public readonly Expression $c;

    public function __construct(Tensor|Expression $x, array $p, Tensor|Expression|null $h0 = null, Tensor|Expression|null $c0 = null)
    {
        [$t, $b] = $x->shape->toArray();
        $hs = $p['weight_hh']->shape->toArray()[1];
        $zero = fn() => new BroadcastTo(new Cast(0.0, $x->dtype), [$b, $hs]);
        $scan = new Scan(function (array $s, callable $row) use ($x, $p) {
            $cell = new LstmCell($row($x), $s['h'], $s['c'], $p);
            return [['h' => $cell->h, 'c' => $cell->c], ['y' => $cell->h]];
        }, ['h' => $h0 ?? $zero(), 'c' => $c0 ?? $zero()], $t);
        parent::__construct($scan->values['y']);
        $this->y = $this;
        $this->h = $scan->carries['h'];
        $this->c = $scan->carries['c'];
    }
}
