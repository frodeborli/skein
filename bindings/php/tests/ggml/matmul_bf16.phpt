--TEST--
ggml-cuda: a product of BFloat16 values (a BFloat16 training step's: activations, weights cast from their masters, gradients; the operands as views too) at matmul precision 'medium' is vision.cu's product (the plan's matmul_views counter) on the BFloat16 operands as they are, Float32 sums, the result rounded to BFloat16 once, not widened to Float32 copies first; within the matmul contract of the reference; SKEIN_GGML_NO_BF16_MATMUL=1 gives the old translation (no product of views)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
require_once __DIR__ . '/../matmul_bound.inc';
use Buffers\DType;
use Skein\{Cast, Graph, Input, MatMul, Maximum, Mul, Neg, Sum, Transpose};
use function Skein\grad;

$ref = new Skein\Project(backend: 'reference');
$abs = fn($v) => new Maximum($v, new Neg($v));
$b16 = fn($x) => new Cast($x, DType::BFloat16);
$f32 = fn($x) => new Cast($x, DType::Float32);
[$M, $K, $N] = [96, 200, 130];
$cases = [
    'x rows by a weight' => [[3, 70, $K], [$K, $N], fn($a, $b, $r) => ['y' => $f32(new MatMul($b16($a), $b16($b)))]],
    'a transposed (dW)' => [[$K, $M], [$K, $N], fn($a, $b, $r) => ['y' => $f32(new MatMul(new Transpose($b16($a)), $b16($b)))]],
    'b transposed (dx)' => [[$M, $K], [$N, $K], fn($a, $b, $r) => ['y' => $f32(new MatMul($b16($a), new Transpose($b16($b))))]],
    'gradients' => [[2, $M, $K], [$N, $K], fn($a, $b, $r) => grad(new Sum(new Mul($f32(new MatMul($b16($a), new Transpose($b16($b)))), $r)), ['a' => $a, 'b' => $b])],
];
$bad = 0;
foreach ([false, true] as $off) {
    if ($off) putenv('SKEIN_GGML_NO_BF16_MATMUL=1');
    foreach ($cases as $name => [$as, $bs, $make]) {
        $in = ['a' => vis_rand($as), 'b' => vis_rand($bs, 0.5)] + ($name === 'gradients' ? ['r' => vis_rand([2, $M, $N])] : []);
        $A = new Input('a', DType::Float32, $as); $B = new Input('b', DType::Float32, $bs); $R = new Input('r', DType::Float32, [2, $M, $N]);
        $g = new Graph($make($A, $B, $R));
        $S = array_map('vis_flat', $ref->compute(new Graph($make($abs($A), $abs($B), $abs($R))), $in));
        $pr = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
        $got = array_map('vis_flat', $pr->compute($g, $in));
        $want = array_map('vis_flat', $ref->compute($g, $in));
        $n = 0;
        $plan = $pr->plan($g);
        array_walk_recursive($plan, function ($v, $k) use (&$n) { if ($k === 'matmul_views') $n += $v; });
        if (($n > 0) === $off) { $bad++; echo "$name" . ($off ? ' (off)' : '') . ": $n products of views\n"; }
        $tol = matmul_bound('medium', max($K, 2 * $M));
        foreach ($want as $k => $wv) {
            $worst = 0.0;
            foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / max(abs($S[$k][$i]), 1e-30));
            if ($worst > $tol) { $bad++; printf("%s, result %d: %.3g of the absolute sum off (bound %.3g)%s\n", $name, $k, $worst, $tol, vis_seed()); }
        }
    }
}
echo $bad ? "$bad off\n" : "BFloat16 products: products of views, within the contract; the old translation with the switch\n";
?>
--EXPECT--
BFloat16 products: products of views, within the contract; the old translation with the switch
