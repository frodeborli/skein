<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\{Expression, Parameter};
use Skein\train\Rng;

/**
 * torch.nn.GRU, one layer, sequence first, built on $input [T, B, I] (its shape known) from the state $h0 ([B, H], zeros when null): a scan
 * (functional\Gru). The layer is the outputs [T, B, H]; outputs(): [outputs, h] (the last state). Parameters as PyTorch names them: weight_ih_l0
 * [3H, I], weight_hh_l0 [3H, H], bias_ih_l0, bias_hh_l0 [3H], each U(-1/sqrt(H), 1/sqrt(H)) from $rng
 */
final class GRU extends Expression
{
    public readonly Parameter $weight_ih_l0, $weight_hh_l0, $bias_ih_l0, $bias_hh_l0;
    private array $results;

    public function __construct(int $inputSize, int $hidden, Expression $input, Tensor|Expression|null $h0 = null, ?Rng $rng = null, ?string $name = null)
    {
        $n = fn(string $p) => $name === null ? null : "$name.$p";
        $k = 1.0 / sqrt($hidden);
        $this->weight_ih_l0 = new Parameter(init\uniform([3 * $hidden, $inputSize], $rng, -$k, $k), $n('weight_ih_l0'));
        $this->weight_hh_l0 = new Parameter(init\uniform([3 * $hidden, $hidden], $rng, -$k, $k), $n('weight_hh_l0'));
        $this->bias_ih_l0 = new Parameter(init\uniform([3 * $hidden], $rng, -$k, $k), $n('bias_ih_l0'));
        $this->bias_hh_l0 = new Parameter(init\uniform([3 * $hidden], $rng, -$k, $k), $n('bias_hh_l0'));
        $gru = new functional\Gru($input, ['weight_ih' => $this->weight_ih_l0, 'weight_hh' => $this->weight_hh_l0, 'bias_ih' => $this->bias_ih_l0, 'bias_hh' => $this->bias_hh_l0], $h0);
        $this->results = [$gru, $gru->h];
        parent::__construct($gru);
    }

    public function outputs(): array
    {
        return [$this, $this->results[1]];
    }
}
