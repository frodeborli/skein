<?php
namespace Skein\nn\functional;

use Buffers\Tensor;
use Skein\{BroadcastTo, Cast, Expression, Scan};

/**
 * A GRU over a sequence x [T, B, I] (torch.nn.GRU, one layer, sequence first) from h0 ([B, H]; zeros when null): a Scan of GruCell over T. The
 * object is the outputs [T, B, H]; ->h the last state.
 */
final class Gru extends Expression
{
    /** the outputs, h of every step [T, B, H] (this object) */
    public readonly Expression $y;
    /** the last hidden state */
    public readonly Expression $h;

    public function __construct(Tensor|Expression $x, array $p, Tensor|Expression|null $h0 = null)
    {
        [$t, $b] = $x->shape->toArray();
        $hs = $p['weight_hh']->shape->toArray()[1];
        $scan = new Scan(function (array $s, callable $row) use ($x, $p) {
            $h = new GruCell($row($x), $s['h'], $p);
            return [['h' => $h], ['y' => $h]];
        }, ['h' => $h0 ?? new BroadcastTo(new Cast(0.0, $x->dtype), [$b, $hs])], $t);
        parent::__construct($scan->values['y']);
        $this->y = $this;
        $this->h = $scan->carries['h'];
    }
}
