<?php // SPDX-License-Identifier: MIT OR Apache-2.0
namespace Skein\nn;

use Buffers\TensorAggregate;
use Skein\{Expression, Parameter};
use Skein\train\Rng;

/**
 * torch.nn.LSTM, one layer, sequence first, built on $input [T, B, I] (its shape known) from the state [$h0, $c0] ([B, H] each, zeros when null): a
 * scan (functional\Lstm). The layer is the outputs [T, B, H] (->output); ->hidden and ->cell the last state. Parameters as PyTorch names them:
 * weight_ih_l0 [4H, I], weight_hh_l0 [4H, H], bias_ih_l0, bias_hh_l0 [4H], each U(-1/sqrt(H), 1/sqrt(H)) from $rng
 */
final class LSTM extends Expression
{
    use \Skein\ItselfAs;
    const ITSELF = 'output';

    public readonly Parameter $weight_ih_l0, $weight_hh_l0, $bias_ih_l0, $bias_hh_l0;
    /** the outputs, h of every step [T, B, H] (this object) */
    public readonly Expression $output;
    /** the last hidden state */
    public readonly Expression $hidden;
    /** the last cell state */
    public readonly Expression $cell;

    public function __construct(int $inputSize, int $hidden, Expression $input, ?TensorAggregate $h0 = null, ?TensorAggregate $c0 = null, ?Rng $rng = null, ?string $name = null)
    {
        $n = static fn(string $p) => $name === null ? null : "$name.$p";
        $k = 1.0 / sqrt($hidden);
        $this->weight_ih_l0 = new Parameter(init\uniform([4 * $hidden, $inputSize], $rng, -$k, $k), $n('weight_ih_l0'));
        $this->weight_hh_l0 = new Parameter(init\uniform([4 * $hidden, $hidden], $rng, -$k, $k), $n('weight_hh_l0'));
        $this->bias_ih_l0 = new Parameter(init\uniform([4 * $hidden], $rng, -$k, $k), $n('bias_ih_l0'));
        $this->bias_hh_l0 = new Parameter(init\uniform([4 * $hidden], $rng, -$k, $k), $n('bias_hh_l0'));
        $lstm = new functional\Lstm($input, ['weight_ih' => $this->weight_ih_l0, 'weight_hh' => $this->weight_hh_l0, 'bias_ih' => $this->bias_ih_l0, 'bias_hh' => $this->bias_hh_l0], $h0, $c0);
        $this->hidden = $lstm->hidden;
        $this->cell = $lstm->cell;
        parent::__construct($lstm);
        unset($this->output);   /* (itself: ItselfAs) */
    }
}
