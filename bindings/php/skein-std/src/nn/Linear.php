<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;
use Skein\train\Rng;

/** torch.nn.Linear: x W^T + b; weight [out, in], bias [out] (PyTorch's initialisation, from $rng) */
final class Linear extends Layer
{
    public Tensor|Expression $weight;
    public Tensor|Expression|null $bias;

    public function __construct(int $in, int $out, ?Rng $rng = null, bool $bias = true)
    {
        $rng ??= Rng::default();   // (none given: the library's generator, Skein\seed())
        [$this->weight, $this->bias] = init\linear($in, $out, $rng, $bias);
    }

    public function __invoke(Tensor|Expression $x): Expression
    {
        return linear($x, $this->weight, $this->bias);
    }
}
