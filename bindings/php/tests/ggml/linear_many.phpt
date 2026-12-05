--TEST--
ggml-cuda: a Float16 weight's product of many rows (128 or more: vision.cu's staged product, cuBLAS with 16-bit operands and a Float32 result) is within matmul's narrow-weight contract of the reference, |error| <= 2^-10 sum |x w|: row counts around the threshold, odd sizes, a batch, values beyond Float16's range in the sum; the same with linear_kernel=off
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [])) echo 'skip no ggml-cuda'; ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Add, Graph, Input, MatMul, Maximum, Neg, Permute};

$ref = new Skein\Project(backend: 'reference');
$bad = 0; $n = 0; $own = [];
$cases = [   /* x's shape, outputs, the scale of x */
    '127 rows (ggml\'s)' => [[127, 33], 17, 1.0], '128 rows' => [[128, 33], 17, 1.0], '[2, 77, 65] -> 130' => [[2, 77, 65], 130, 1.0], '1000 rows, one output' => [[1000, 7], 1, 1.0],
    '[3, 100, 1] -> 5' => [[3, 100, 1], 5, 1.0], '[4, 4, 64, 320] -> 96' => [[4, 4, 64, 320], 96, 3.0], 'large values (sums past 65504)' => [[200, 64], 9, 3000.0],
];
foreach ($cases as $name => [$xs, $O, $scale]) {
    $K = end($xs);
    $w = vis_rand([$O, $K], 1.0, DType::Float16);
    $in = ['x' => vis_rand($xs, $scale)];
    $x = new Input('x', DType::Float32, $xs);
    $abs = fn($v) => new Maximum($v, new Neg($v));
    $g = new Graph(['y' => new Add(new MatMul($x, new Permute($w, [1, 0])), vis_rand([$O]))]);
    $gb = new Graph(['y' => new MatMul($abs($x), new Permute($abs(new Skein\Cast($w, DType::Float32)), [1, 0]))]);   /* sum |x w| */
    $want = vis_flat($ref->compute($g, $in)[0]);
    $bound = vis_flat($ref->compute($gb, $in)[0]);
    /* f16_sums=on: the sums in Float16 too (a looser contract the caller asks for): each of the K additions rounds to Float16, so
     * |error| <= (2^-10 + K 2^-11) sum |x w|; a sum past Float16's range is INF there, so not the last case */
    foreach (['' => [], ' linear_kernel=off' => ['linear_kernel' => 'off'], ' f16_sums=on' => ['f16_sums' => 'on']] as $label => $opts) {
        if ($label === ' f16_sums=on' && $scale > 100) continue;
        $rel = $label === ' f16_sums=on' ? 2 ** -10 + $K * 2 ** -11 : 2 ** -10;
        $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'] + $opts);
        $got = vis_flat($p->compute($g, $in)[0]);
        if ($label === '') $own[$name] = $p->stats($g)['plans'][0]['backend_info']['own_nodes'] ?? 0;
        $n++;
        $worst = 0.0;
        // (widen round 4) plus the Float32 rounding of the bias's sum, outside the product's contract: with K = 1 a product can be small
        // next to its bias, and that rounding alone was 2.02 times the product's bound (seed 1251267317, '[3, 100, 1] -> 5')
        foreach ($want as $j => $v) $worst = max($worst, abs($v - $got[$j]) / ($rel * $bound[$j] + 2 ** -23 * abs($v) + 1e-30));
        if (!($worst <= 1.0)) { $bad++; printf("%s%s: %.3g times the contract's bound\n", $name, $label, $worst); }
    }
}
echo $bad ? "$bad of $n products out of the contract" . vis_seed() . "\n" : "every product within the contract\n";
echo 'own nodes: ', json_encode(array_values($own)), "\n";
?>
--EXPECT--
every product within the contract
own nodes: [0,1,1,1,1,1,1]
