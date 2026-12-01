<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn\functional;

use Buffers\TensorAggregate;
use Skein\{BroadcastTo, Cast, Expression, Scan};

/**
 * A GRU over a sequence x [T, B, I] (torch.nn.GRU, one layer, sequence first) from h0 ([B, H]; zeros when null): a Scan of GruCell over T. The
 * object is the outputs [T, B, H] (->output); ->hidden the last state.
 */
final class Gru extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'output';

    /** the outputs, h of every step [T, B, H] (this object) */
    public readonly Expression $output;
    /** the last hidden state */
    public readonly Expression $hidden;

    public function __construct(TensorAggregate $x, array $p, ?TensorAggregate $h0 = null)
    {
        [$t, $b] = $x->getShape()->toArray();
        $hs = $p['weight_hh']->shape->toArray()[1];
        $scan = new Scan(static function (array $s, callable $row) use ($x, $p) {
            $h = new GruCell($row($x), $s['h'], $p);
            return [['h' => $h], ['y' => $h]];
        }, ['h' => $h0 ?? new BroadcastTo(new Cast(0.0, $x->getDType()), [$b, $hs])], $t);
        parent::__construct($scan->values['y']);
        unset($this->output);   /* (itself: ItselfAs) */
        $this->hidden = $scan->carries['h'];
    }
}
