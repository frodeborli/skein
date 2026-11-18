<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* round 58: a chain with a Callback between fixed stages (and a data source), computed on one backend: the values the reference backend gives */
use Buffers\{Buffer, DType, Tensor};
use Skein\{Expression, Input, Parameter, Mul, Clamp, Graph};

function cb_check(string $backend, array $options = []): void
{
    $f = fn(array $v, array $s) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s);
    $host = fn(Tensor $t) => json_encode(($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray());
    $w = new Parameter($f([2.0, -1.0], [2]));
    $calls = 0;
    $x = new Input('x', DType::Float32, [null, 2]);
    $e = Expression::of($x, new Mul(null, $w), function (Tensor $t) use (&$calls, $f): Tensor {
        $calls++;
        return $f(array_map(fn($v) => $v * 10, array_merge(...$t->toArray())), $t->shape->toArray());
    }, new Clamp(null, -15.0, 15.0));
    $src = Expression::of(fn(): Tensor => $f([1, 2, 3], [3]), new Mul(null, 2.0));
    $recipe = Expression::of($x, fn(Tensor $t) => new Mul($t, 3.0));   // (a recipe the callback returns: computed at once)
    $xv = $f([1, 2, 3, 4], [2, 2]);
    $want = [];
    foreach (['reference' => [], $backend => $options] as $be => $opts) {
        $g = new Graph(['y' => $e, 's' => $src, 'r' => $recipe]);
        [$y, $s, $r] = (new Skein\Project(backend: $be, options: $opts))->compute($g, ['x' => $xv], 'y', 's', 'r');
        $got = [$host($y), $host($s), $host($r)];
        if ($be === 'reference') { $want = $got; continue; }
        echo $got === $want ? "callback on $be: as the reference backend\n" : "callback on $be: " . json_encode($got) . ' vs ' . json_encode($want) . "\n";
    }
    echo "the callback ran $calls times\n";
}
