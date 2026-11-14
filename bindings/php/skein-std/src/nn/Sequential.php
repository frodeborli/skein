<?php
namespace Skein\nn;

use Buffers\Tensor;
use Skein\Expression;

/** torch.nn.Sequential: the layers one after another, each given the previous one's result; its values named by position ("0.weight", "1.running_mean") */
final class Sequential extends Module
{
    /** @var list<Module> */
    public array $layers;

    public function __construct(Module ...$layers)
    {
        $this->layers = array_values($layers);
    }

    public function children(): array
    {
        return $this->layers;   /* (named by position) */
    }

    public function __invoke(Tensor|Expression $x): Tensor|Expression
    {
        foreach ($this->layers as $l) $x = $l($x);
        return $x;
    }
}
