--TEST--
grad() (widen round 5): the gradient of a stack [L, ...] read one slice per layer is one concat of the slices' gradients (zeros in the gaps), not L
stack-sized tensors added up; the same values as the sum, on the reference backend and on every ggml device; overlapping slices still add
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType};
use Skein\{Input, Graph, Op, Reshape, Slice, Sum, Mul, Cast};
use function Skein\grad;

function ops(Skein\Expression $e): array   /* the operations of $e's graph, counted */
{
    $seen = new SplObjectStorage(); $n = []; $st = [$e];
    while ($st) { $x = array_pop($st); if ($seen->offsetExists($x)) continue; $seen[$x] = true; $n[$x->op->value] = ($n[$x->op->value] ?? 0) + 1; foreach ($x->operands as $o) if ($o instanceof Skein\Expression) $st[] = $o; }
    return $n;
}
[$L, $R, $C] = [6, 3, 4];
$w = new Input('w', DType::Float32, [$L, $R, $C]);
$xs = $vals = [];
$y = null;
foreach ([0, 1, 2, 4, 5] as $l) {   /* layer 3 unread: zeros there */
    $x = new Input("x$l", DType::Float32, [$R, $C]);
    $vals["x$l"] = T(DType::Float32, [$R, $C], array_map(fn($i) => ($i + 1) * ($l + 1) * 0.25, range(0, $R * $C - 1)));
    $t = new Sum(new Mul(new Cast(new Reshape(new Slice($w, [[$l, $l + 1]]), [$R, $C]), DType::Float16), new Cast($x, DType::Float16)));
    $y = $y ? $y + $t : $t;
}
$g = grad(new Cast($y, DType::Float32), [$w])[0];
$n = ops($g);
echo 'concat ', $n['concat'] ?? 0, ', update_slice ', $n['update_slice'] ?? 0, "\n";
$want = [];
for ($l = 0; $l < $L; $l++) for ($i = 0; $i < $R * $C; $i++) $want[] = isset($vals["x$l"]) ? ($i + 1) * ($l + 1) * 0.25 : 0.0;
$vals['w'] = T(DType::Float32, [$L, $R, $C], array_fill(0, $L * $R * $C, 1.0));
$targets = ['reference' => null];
foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-rpc')) $targets["ggml $d"] = $d;
foreach ($targets as $name => $d) {
    $p = $d === null ? new Skein\Project(backend: 'reference') : new Skein\Project(backend: 'ggml', options: ['device' => $d]);
    $gg = new Graph(['g' => $g]);
    $got = $p->compute($gg, array_intersect_key($vals, $gg->inputs))[0];
    $got = ($got->buffer->device->hostAccessible ? $got : $got->to(Buffers\CpuDevice::get()))->toArray();
    $flat = []; array_walk_recursive($got, function ($v) use (&$flat) { $flat[] = $v; });
    $bad = 0; foreach ($flat as $i => $v) $bad += (int)(abs($v - $want[$i]) > 1e-6 * max(1.0, abs($want[$i])));
    $okDevices[] = "$name " . ($bad ? "$bad wrong" : 'exact');
}
echo implode("\n", array_filter($okDevices, fn($s) => str_contains($s, 'wrong'))) ?: "every target as the sum", "\n";
// slices that overlap: their sum, as before
$o = grad(new Sum(new Slice($w, [[0, 2]])) + new Sum(new Slice($w, [[1, 3]])), [$w])[0];
$n = ops($o);
echo 'overlapping: concat ', $n['concat'] ?? 0, ', update_slice ', $n['update_slice'] ?? 0, ', add ', $n['add'] ?? 0, "\n";
$go = new Graph(['g' => $o]);
$r = (new Skein\Project(backend: 'reference'))->compute($go, array_intersect_key(['w' => $vals['w']], $go->inputs))[0]->toArray();
echo json_encode(array_map(fn($m) => $m[0][0], $r)), "\n";
?>
--EXPECT--
concat 1, update_slice 0
every target as the sum
overlapping: concat 0, update_slice 2, add 1
[1,2,1,0,0,0]
