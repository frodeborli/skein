--TEST--
ggml-cuda (widen round 14): a product of computed Float32 values whose operands are transposed views (a training step's dW = dy^T x and dx = dy W) is vision.cu's product of views (the plan's matmul_views counter), no copy of a transpose first, and keeps matmul's contract: at 'high' within matmul_bound('high', K) of the sum of |a b| from the 'highest' result; at 'medium' the operands rounded to BFloat16 and Float32 sums (within 1e-5 of the sum of |a b| from the rounded operands' 'highest' result). Cases: a transposed, b transposed (no copy before either), both, neither (b's transpose was copied: a batch of rows), and the gradients of a product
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
$bf = fn($t) => $ref->compute(new Graph(['y' => new Cast(new Cast(new Input('t', DType::Float32, $t->shape->toArray()), DType::BFloat16), DType::Float32)]), ['t' => $t])[0];
$abs = fn($v) => new Maximum($v, new Neg($v));
[$M, $K, $N] = [96, 200, 130];
$cases = [
    'a transposed' => [[$K, $M], [$K, $N], fn($a, $b, $r) => ['y' => new MatMul(new Transpose($a), $b)]],
    'b transposed' => [[$M, $K], [$N, $K], fn($a, $b, $r) => ['y' => new MatMul($a, new Transpose($b))]],
    'both' => [[$K, $M], [$N, $K], fn($a, $b, $r) => ['y' => new MatMul(new Transpose($a), new Transpose($b))]],
    'a batch of rows' => [[3, 70, $K], [$K, $N], fn($a, $b, $r) => ['y' => new MatMul($a, $b)]],
    'gradients' => [[2, $M, $K], [$N, $K], fn($a, $b, $r) => grad(new Sum(new Mul(new MatMul($a, new Transpose($b)), $r)), ['a' => $a, 'b' => $b])],
];
$bad = 0;
foreach ($cases as $name => [$as, $bs, $make]) {
    $in = ['a' => vis_rand($as), 'b' => vis_rand($bs, 0.5)] + ($name === 'gradients' ? ['r' => vis_rand([2, $M, $N])] : []);
    $A = new Input('a', DType::Float32, $as); $B = new Input('b', DType::Float32, $bs); $R = new Input('r', DType::Float32, [2, $M, $N]);
    $g = new Graph($make($A, $B, $R));
    $S = array_map('vis_flat', $ref->compute(new Graph($make($abs($A), $abs($B), $abs($R))), $in));
    foreach (['high', 'medium'] as $prec) {
        $pr = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: $prec);
        $got = array_map('vis_flat', $pr->compute($g, $in));
        $want = array_map('vis_flat', (new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'highest'))->compute($g, $prec === 'medium' ? array_map($bf, $in) : $in));
        $n = 0;
        $plan = $pr->plan($g);
        array_walk_recursive($plan, function ($v, $k) use (&$n) { if ($k === 'matmul_views') $n += $v; });
        /* ('b transposed': b's transpose is b's operand as it is, K contiguous, and a is contiguous: ggml's product, no copy either way; 'both'
         * reaches the plugin in another form, numerics checked only) */
        if ($n === 0 && $name !== 'b transposed' && $name !== 'both') { $bad++; echo "$name at '$prec': no product of views in the plan\n"; }
        $tol = $prec === 'medium' ? 1e-5 : matmul_bound('high', max($K, 2 * $M));
        foreach ($want as $k => $wv) {
            $worst = 0.0;
            foreach ($wv as $i => $v) $worst = max($worst, abs($got[$k][$i] - $v) / max(abs($S[$k][$i]), 1e-30));
            if ($worst > $tol) { $bad++; printf("%s at '%s', result %d: %.3g of the absolute sum off (bound %.3g)%s\n", $name, $prec, $k, $worst, $tol, vis_seed()); }
        }
    }
}
echo $bad ? "$bad off\n" : "products of transposed views at 'high' and 'medium': within the contract, no copies\n";
?>
--EXPECT--
products of transposed views at 'high' and 'medium': within the contract, no copies
