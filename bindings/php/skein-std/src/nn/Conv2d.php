<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;
use Skein\train\Rng;

/** torch.nn.Conv2d (groups 1): x [N, C, H, W]; weight [out, in, kh, kw], bias [out] (PyTorch's initialisation, from $rng) */
final class Conv2d extends Layer
{
    public Tensor|Expression $weight;
    public Tensor|Expression|null $bias;

    public function __construct(int $in, int $out, array|int $kernel, ?Rng $rng = null, public readonly array|int $stride = 1, public readonly array|int $padding = 0,
        public readonly array|int $dilation = 1, bool $bias = true)
    {
        $rng ??= Rng::default();   // (none given: the library's generator, Skein\seed())
        [$this->weight, $this->bias] = init\conv2d($in, $out, $kernel, $rng, $bias);
    }

    public function __invoke(Tensor|Expression $x): Expression
    {
        return conv2d($x, $this->weight, $this->bias, $this->stride, $this->padding, $this->dilation);
    }
}
