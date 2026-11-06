--TEST--
iree: integer reductions on every target equal the reference backend: the maximum of negative Int32 values (IREE's GPU code padded with 0), min written as -max(-x), Int32 and Int64 sums (64-bit reductions do not compile for CUDA: a tree of additions), and the argmax pattern (x == max(x), where, the first position) over 1,024 and 248,320 values
--SKIPIF--
<?php require __DIR__ . '/helpers.inc'; skip_without_compiler(); ?>
--INI--
skein.iree_cache_dir=/tmp/buffers-iree-phpt-cache
--FILE--
<?php
require __DIR__ . '/helpers.inc';
use Buffers\DType;
use Skein\{Input, Graph};
use function Skein\{cast, max, where, equal, less, neg, reshape, arange, sum};

$targets = ['iree-cpu' => []];
foreach (Skein\iree\devices() as $d) if ($d['kind'] !== 'cpu' && !str_contains($d['label'], 'llvmpipe') && !getenv('SKEIN_IREE_NO_GPU')) $targets[$d['name']] ??= ['target' => $d['name']];
$bad = [];
foreach ([1024, 248320] as $n) {
    $vals = []; for ($i = 0; $i < $n; $i++) $vals[] = (($i * 7919) % 20011) / 1000 - 10;
    $vals[(int)($n * 0.3)] = 25.0; $vals[(int)($n * 0.7)] = 25.0;   // the maximum twice: the first wins
    $x = new Input('x', DType::Float32, [1, $n]);
    $idx = reshape(arange(0, $n, 1, DType::Int32), [1, $n]);
    $hit = equal($x, max($x, 1, true));
    $i32 = cast($x, DType::Int32);
    $g = new Graph([
        'argmax' => neg(max(neg(where($hit, $idx, $n)), 1)),
        'max_negative' => max(neg(where($hit, $idx, $n)), 1),
        'max_i32' => max($i32, 1),
        'sum_i32' => sum($i32, 1),
        'count' => sum(cast(less($x, 0.0), DType::Int32), 1),
        'max_i64' => max(cast($x, DType::Int64), 1),
        'sum_i64' => sum(cast($x, DType::Int64), 1),
    ]);
    $in = ['x' => f32($vals, [1, $n])];
    $want = json_encode(array_map('vals', $g->withBackend('reference')->compute($in)));
    foreach ($targets as $name => $o) {
        try { $got = json_encode(array_map('vals', $g->withBackend('iree', $o)->compute($in))); } catch (Throwable $e) { $got = 'ERROR ' . substr($e->getMessage(), 0, 160); }
        if ($got !== $want) $bad[] = "$name n=$n: $got instead of $want";
    }
}
echo $bad ? implode("\n", $bad) : 'equal on every target', "\n";
?>
--EXPECT--
equal on every target
