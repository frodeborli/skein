--TEST--
ggml: the argmax of a product with a vocabulary-sized Float16 or BFloat16 weight (a model's head under greedy decoding) reads a 4-bit copy of the weight and the dense rows of the candidates on ggml-cuda (round 98, qhead.cu): the reference's argmax for 1, 3, 16 and 20 rows (20: the product is made in parts of 16 rows, read whole), where the 4-bit copy alone would choose another row, equal rows (the lowest index), a row of NaN; topk() of 1 the same way (the MTP round's greedy token); the same with quant_head=off; not under numerics 'exact' or matmul precision 'highest'
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Arange, Cast, Equal, MatMul, Max, Neg, Permute, Reshape, Topk, Where};

// skein-std's Argmax (as argmax_parts.phpt)
function first($x, int $n) { $idx = new Reshape(new Arange(0, $n, 1, DType::Int32), [1, $n]); return new Cast(new Neg(new Max(new Neg(new Where(new Equal($x, new Max($x, -1, true)), $idx, $n)), -1)), DType::Int64); }
function am($x, int $n) { $r = first($x, $n); return new Where(new Equal($r, $n), first(new Cast(new Equal(new Cast(new Equal($x, $x), DType::Bool), false), DType::Float32), $n), $r); }
$N = 40000; $K = 96;
$f32 = fn(array $s, array $v) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $s);
$flat = function ($t) { if (!$t->buffer->device->hostAccessible) $t = $t->to(Buffers\CpuDevice::get()); $o = []; $j = $t->jsonSerialize(); array_walk_recursive($j, function ($x) use (&$o) { $o[] = $x; }); return $o; };
$ref = new Project(backend: 'reference');
mt_srand(11);
$r = fn() => mt_rand() / mt_getrandmax() - 0.5;
$w = [];
for ($k = 0; $k < $N * $K; $k++) $w[] = $r() * 0.1;
// the activations: rows 0 .. 19
$xs = [];
for ($k = 0; $k < 20 * $K; $k++) $xs[] = $r() * 4;
// row 5 of the weight is the largest for x row 0; row 30005 is row 5 plus less than half a 4-bit step along x row 0: the dense product's largest, which
// the 4-bit copy cannot tell from row 5 (it picks one by its rounding)
for ($k = 0; $k < $K; $k++) { $w[5 * $K + $k] = 0.05 * ($xs[$k] > 0 ? 1 : -1) + $r() * 0.01; $w[30005 * $K + $k] = $w[5 * $K + $k] + 0.0004 * ($xs[$k] > 0 ? 1 : -1); }
// rows 777 and 20777 are equal and the largest for x row 1: the lower index
for ($k = 0; $k < $K; $k++) $w[777 * $K + $k] = $w[20777 * $K + $k] = 0.05 * ($xs[$K + $k] > 0 ? 1 : -1);
// the last row the largest for x row 2
for ($k = 0; $k < $K; $k++) $w[($N - 1) * $K + $k] = 0.05 * ($xs[2 * $K + $k] > 0 ? 1 : -1);
$wf = $f32([$N, $K], $w);
unset($w);
$nan = $xs; $nan[7] = NAN;   // x row 0 with a NaN: every value of the row is NaN, the first of them
$bad = [];
foreach ([DType::Float16, DType::BFloat16] as $dt) {
    $W = $ref->compute(new Graph(['w' => new Cast($wf, $dt)]), [])[0];
    $lin = fn($x) => new MatMul($x, new Permute(new Cast($W, DType::Float32), [1, 0]));
    foreach ([1, 3, 16, 20] as $rows) {
        $x = new Input('x', DType::Float32, [$rows, $K]);
        $g = new Graph(['i' => am($lin($x), $N)]);
        $gl = new Graph(['y' => $lin($x)]);
        foreach (['plain' => $xs, 'nan' => $nan] as $what => $vals) {
            $in = ['x' => $f32([$rows, $K], array_slice($vals, 0, $rows * $K))];
            $want = $flat($ref->compute($g, $in)[0]);
            $y = $flat($ref->compute($gl, $in)[0]);
            if ($what === 'plain' && ($want[0] !== 30005 || ($rows > 1 && $want[1] !== 777) || ($rows > 2 && $want[2] !== $N - 1))) $bad[] = "$dt->name $rows: the reference gives " . json_encode(array_slice($want, 0, 3));
            foreach (Skein\backends()['ggml'] as $dev) {
                if (str_starts_with($dev, 'ggml-rpc')) continue;
                $cuda = str_starts_with($dev, 'ggml-cuda');
                // [settings, whether ggml-cuda reads the 4-bit copy]: a BFloat16 weight's product at 'medium' only (as its product takes the weight narrow)
                $cases = ['default' => [[], true], 'off' => [['options' => ['quant_head' => 'off']], false], 'highest' => [['matmulPrecision' => 'highest'], false], 'exact' => [['numerics' => 'exact'], false],
                    'high' => [['matmulPrecision' => 'high'], $dt === DType::Float16]];
                foreach ($cases as $name => [$set, $quant]) {
                    $opt = ['device' => $dev] + ($set['options'] ?? []); unset($set['options']);
                    $p = new Project(...['backend' => 'ggml', 'options' => $opt] + $set);
                    $got = $flat($p->compute($g, $in)[0]);
                    $label = "$dev $dt->name $rows rows, $what, $name";
                    foreach ($want as $j => $i) {   // the reference's index, or (sums in another order) an index whose value is the largest within Float32's rounding
                        if ($got[$j] === $i) continue;
                        if ($what === 'plain' && $got[$j] >= 0 && $got[$j] < $N && abs($y[$j * $N + $got[$j]] - $y[$j * $N + $i]) <= 1e-5 * abs($y[$j * $N + $i]) && !in_array($j, [0, 1, 2], true)) continue;
                        $bad[] = "$label: row $j is {$got[$j]}, the reference's $i";
                    }
                    $n = array_sum(array_column(array_column($p->stats($g)['plans'], 'backend_info'), 'quant_heads'));
                    if ($n !== ($cuda && $quant && $rows <= 16 ? 1 : 0)) $bad[] = "$label: $n argmaxes through a 4-bit copy";
                }
                if ($what === 'plain') {   // topk() of 1: the same index (a row with a NaN is an error there)
                    $gt = new Graph(['i' => new Reshape((new Topk($lin($x), 1, -1))->indices, [$rows])]);
                    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
                    $got = $flat($p->compute($gt, $in)[0]);
                    foreach ($want as $j => $i) if ($got[$j] !== $i && in_array($j, [0, 2], true)) $bad[]   // (row 1's equal values: topk()'s order of them is the device's)
                        = "$dev $dt->name $rows rows, topk: row $j is {$got[$j]}, the reference's $i";
                    $n = array_sum(array_column(array_column($p->stats($gt)['plans'], 'backend_info'), 'quant_heads'));
                    if ($n !== ($cuda && $rows <= 16 ? 1 : 0)) $bad[] = "$dev $dt->name $rows rows, topk: $n argmaxes through a 4-bit copy";
                }
            }
        }
    }
}
echo $bad ? implode("\n", array_slice($bad, 0, 20)) : 'every device: the reference\'s argmax', "\n";
?>
--EXPECT--
every device: the reference's argmax
