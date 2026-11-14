<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;
use Skein\train\Rng;

/**
 * torch.nn.LSTM, one layer, sequence first: x [T, B, I]; [h0, c0]: the state ([B, H] each, zeros when null). Weights as PyTorch names them: weight_ih_l0 [4H, I], weight_hh_l0 [4H, H],
 * bias_ih_l0, bias_hh_l0 [4H], each U(-1/sqrt(H), 1/sqrt(H)) from $rng. Returns [outputs [T, B, H], h, c] (Skein\nn\lstm(): a scan)
 */
final class LSTM extends Layer
{
    public Tensor|Expression $weight_ih_l0, $weight_hh_l0, $bias_ih_l0, $bias_hh_l0;

    public function __construct(int $input, int $hidden, ?Rng $rng = null)
    {
        $rng ??= Rng::default();   // (none given: the library's generator, Skein\seed())
        $k = 1.0 / sqrt($hidden);
        $this->weight_ih_l0 = init\uniform([4 * $hidden, $input], $rng, -$k, $k);
        $this->weight_hh_l0 = init\uniform([4 * $hidden, $hidden], $rng, -$k, $k);
        $this->bias_ih_l0 = init\uniform([4 * $hidden], $rng, -$k, $k);
        $this->bias_hh_l0 = init\uniform([4 * $hidden], $rng, -$k, $k);
    }

    public function __invoke(Tensor|Expression $x, Tensor|Expression|null $h0 = null, Tensor|Expression|null $c0 = null): array
    {
        $p = ['weight_ih' => $this->weight_ih_l0, 'weight_hh' => $this->weight_hh_l0, 'bias_ih' => $this->bias_ih_l0, 'bias_hh' => $this->bias_hh_l0];
        return lstm($x, $p, $h0, $c0);
    }
}
