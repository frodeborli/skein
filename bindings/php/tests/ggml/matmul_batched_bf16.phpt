--TEST--
ggml-cuda (compiler 4): a batch of products of BFloat16 operands (autocast's: an attention written out, a head a matrix) is cuBLAS's strided
batch of the operands as they lie, not ggml's product of a widened Float32 copy: the forward's and the gradients' (transposed views), a weight
for every batch too; and a Float32 product of widened BFloat16 values, the BFloat16 values as they lie. Values within BFloat16's rounding
of the reference's
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip no ggml-cuda device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\{CpuDevice, DType};
use Skein\{Cast, Graph, Input, MatMul, Mul, Permute, Sum};
use function Skein\grad;

$flat = function ($t) { $a = ($t->buffer->device->hostAccessible ? $t : $t->to(CpuDevice::get()))->toArray(); $f = []; array_walk_recursive($a, function ($v) use (&$f) { $f[] = $v; }); return $f; };
$f = fn(array $s, float $a) => T(DType::Float32, $s, array_map(fn($i) => sin($i * $a), range(0, array_product($s) - 1)));
foreach ([[[12, 96, 64], [12, 64, 80]], [[2, 3, 72, 64], [2, 3, 64, 136]], [[4, 128, 96], [96, 64]]] as [$as, $bs]) {
    $a = new Input('a', DType::Float32, $as); $b = new Input('b', DType::Float32, $bs);
    $y = new MatMul(new Cast($a, DType::BFloat16), new Cast($b, DType::BFloat16));   /* (as autocast writes a product) */
    $ys = $as; $ys[count($ys) - 1] = end($bs);
    $r = new Input('r', DType::Float32, $ys);
    $gr = grad(new Sum(new Mul(new Cast($y, DType::Float32), $r)), ['a' => $a, 'b' => $b]);
    $g = new Graph(['y' => $y, 'da' => $gr['a'], 'db' => $gr['b']]);
    $vals = ['a' => $f($as, 0.71), 'b' => $f($bs, 0.37), 'r' => $f($ys, 0.13)];
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $p->compute($g, $vals); $want = (new Skein\Project(backend: 'reference'))->compute($g, $vals);
    preg_match_all('/"matmul_views":(\d+)/', str_replace('\\"', '"', json_encode($p->stats($g))), $mm);
    $out = [];
    foreach (['y' => 0, 'da' => 1, 'db' => 2] as $k => $j) {
        $x = $flat($got[$j]); $w = $flat($want[$j]); $sc = max(array_map('abs', $w)); $d = 0.0;
        foreach ($w as $i => $v) $d = max($d, abs($x[$i] - $v));
        $out[] = "$k " . ($d <= 2e-2 * $sc ? "within BFloat16's rounding" : "DIFFERENT ($d of $sc)");
    }
    printf("%s x %s: products of views %d; %s\n", json_encode($as), json_encode($bs), array_sum(array_map('intval', $mm[1])), implode(', ', $out));
}
/* a Float32 product of widened BFloat16 values (a Float32 step reading autocast's BFloat16 activations: the product would round them back):
 * the BFloat16 values as they lie, permuted too; the gradient's dy (Float32) rounded once for both of its products */
$w = fn($e) => new Cast(new Cast($e, DType::BFloat16), DType::Float32);
foreach ([[[96, 12, 64], [80, 12, 64]], [[12, 96, 64], [12, 64, 80]]] as $c => [$as, $bs]) {
    $a = new Input('a', DType::Float32, $as); $b = new Input('b', DType::Float32, $bs);
    $y = $c == 0 ? new MatMul(new Permute($w($a), [1, 0, 2]), new Permute($w($b), [1, 2, 0])) : new MatMul($w($a), $w($b));
    $ys = [12, 96, 80];
    $r = new Input('r', DType::Float32, $ys);
    $gr = grad(new Sum(new Mul($y, $r)), ['a' => $a, 'b' => $b]);
    $g = new Graph(['y' => $y, 'da' => $gr['a'], 'db' => $gr['b']]);
    $vals = ['a' => $f($as, 0.71), 'b' => $f($bs, 0.37), 'r' => $f($ys, 0.13)];
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $p->compute($g, $vals); $want = (new Skein\Project(backend: 'reference'))->compute($g, $vals);
    preg_match_all('/"matmul_views":(\d+)/', str_replace('\\"', '"', json_encode($p->stats($g))), $mm);
    $out = [];
    foreach (['y' => 0, 'da' => 1, 'db' => 2] as $k => $j) {
        $x = $flat($got[$j]); $wv = $flat($want[$j]); $sc = max(array_map('abs', $wv)); $d = 0.0;
        foreach ($wv as $i => $v) $d = max($d, abs($x[$i] - $v));
        $out[] = "$k " . ($d <= 2e-2 * $sc ? "within BFloat16's rounding" : "DIFFERENT ($d of $sc)");
    }
    printf("Float32 of widened %s x %s%s: products of views %d; %s\n", json_encode($as), json_encode($bs), $c == 0 ? ' (permuted)' : '', array_sum(array_map('intval', $mm[1])), implode(', ', $out));
}
?>
--EXPECT--
[12,96,64] x [12,64,80]: products of views 3; y within BFloat16's rounding, da within BFloat16's rounding, db within BFloat16's rounding
[2,3,72,64] x [2,3,64,136]: products of views 3; y within BFloat16's rounding, da within BFloat16's rounding, db within BFloat16's rounding
[4,128,96] x [96,64]: products of views 3; y within BFloat16's rounding, da within BFloat16's rounding, db within BFloat16's rounding
Float32 of widened [96,12,64] x [80,12,64] (permuted): products of views 3; y within BFloat16's rounding, da within BFloat16's rounding, db within BFloat16's rounding
Float32 of widened [12,96,64] x [12,64,80]: products of views 3; y within BFloat16's rounding, da within BFloat16's rounding, db within BFloat16's rounding
