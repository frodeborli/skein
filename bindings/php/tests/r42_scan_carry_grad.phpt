--TEST--
grad() of a scan whose next carry is computed from another next carry (x' = x + p, p' = tanh(x' W): a transformer layer's residual stream and its
pending MLP output): the gradients as unrolled. The body's gradient had the carry x' passed on before p' added its part (round 42)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\grad;
use Skein\{MatMul, Scan, Sum, Tanh};
$F = fn($a, $s) => Buffer::fromString(pack('g*', ...$a))->view(DType::Float32, $s);
$x = new Input('x', DType::Float32, [2, 3]); $q = new Input('q', DType::Float32, [2, 3]); $w = new Input('w', DType::Float32, [3, 3]);
$in = ['x' => $F([0.1, 0.2, -0.3, 0.5, 0.4, -0.1], [2, 3]), 'q' => $F([0.3, -0.1, 0.2, 0.1, 0.05, -0.2], [2, 3]), 'w' => $F([0.3, -0.2, 0.1, 0.5, 0.2, -0.4, 0.1, 0.3, 0.2], [3, 3])];
$fl = function ($t) { $o = []; $a = [$t->toArray()]; array_walk_recursive($a, function ($v) use (&$o) { $o[] = $v; }); return $o; };
foreach ([1, 3] as $L) {
    $sc = new Scan(function (array $c) use ($w) { $nx = $c['x'] + $c['p']; return [['x' => $nx, 'p' => new Tanh(new MatMul($nx, $w))], []]; }, ['x' => $x, 'p' => $q], $L);
    [$sx, $sp] = [$sc->carries['x'], $sc->carries['p']];
    $ux = $x; $up = $q;
    for ($i = 0; $i < $L; $i++) { $ux = $ux + $up; $up = new Tanh(new MatMul($ux, $w)); }
    $worst = 0.0;
    foreach ([[$sx, $sp], [$ux, $up]] as $k => [$a, $b]) $g[$k] = (new Skein\Project(backend: 'reference'))->compute(new Graph(grad(new Sum($a * $a * 0.5) + new Sum($b * 3.0), ['x' => $x, 'q' => $q, 'w' => $w])), $in);
    foreach ($g[0] as $i => $t) foreach (array_map(null, $fl($t), $fl($g[1][$i])) as [$p, $r]) $worst = max($worst, abs($p - $r));
    printf("%d iteration(s): the gradients of x, q and w %s\n", $L, $worst < 1e-5 ? 'as unrolled' : "off by $worst");
}
?>
--EXPECT--
1 iteration(s): the gradients of x, q and w as unrolled
3 iteration(s): the gradients of x, q and w as unrolled
