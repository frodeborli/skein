--TEST--
ggml-cuda (compiler 4): in a training step a softmax whose gradient reads its result is the plugin's, with the mask's sum, the scale's product
and the widening that make its operand (sk_backend.own_steps): fusion leaves them, also where its decision is not measured and where the mask
is computed in the step (the chess model's first looks layer). The scores stay in BFloat16 and y is not held; values within BFloat16's rounding
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip no ggml-cuda device'); ?>
--ENV--
SKEIN_FUSE=1
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\{CpuDevice, DType};
use Skein\{Add, Cast, Graph, Input, MatMul, Mul, Softmax, Sub, Sum};
use function Skein\grad;

$flat = function ($t) { $a = ($t->buffer->device->hostAccessible ? $t : $t->to(CpuDevice::get()))->toArray(); $f = []; array_walk_recursive($a, function ($v) use (&$f) { $f[] = $v; }); return $f; };
foreach ([false, true] as $made) {
    $shape = [2, 2, 160, 840]; $ms = $made ? [1, 2, 160, 840] : [1, 2, 1, 840]; $C = 840; $D = 8;
    $qs = $shape; $qs[3] = $D; $ks = $shape; $ks[2] = $D; $vs = $shape; $vs[2] = $C; $vs[3] = $D;
    $f = fn(array $s, float $a) => T(DType::Float32, $s, array_map(fn($i) => sin($i * $a), range(0, array_product($s) - 1)));
    $q = new Input('q', DType::Float32, $qs); $k = new Input('k', DType::Float32, $ks); $vv = new Input('v', DType::Float32, $vs); $m = new Input('m', DType::Float32, $ms);
    $mk = $made ? new Mul(new Sub($m, 0.25), 2.0) : $m;
    $y = new Softmax(new Add(new Mul(new MatMul(new Cast($q, DType::BFloat16), new Cast($k, DType::BFloat16)), 0.125), $mk), -1);
    $o = new MatMul(new Cast($y, DType::BFloat16), new Cast($vv, DType::BFloat16));   /* (as autocast writes the product) */
    $g = new Graph(grad(new Sum(new Mul($o, $o)), ['q' => $q, 'v' => $vv]));
    $vals = ['q' => $f($qs, 0.71), 'k' => $f($ks, 0.53), 'v' => $f($vs, 0.29), 'm' => T(DType::Float32, $ms, array_map(fn($i) => $i % 5 === 0 ? -1e4 : 0.0, range(0, array_product($ms) - 1)))];
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $p->compute($g, $vals); $want = (new Skein\Project(backend: 'reference'))->compute($g, $vals);
    $js = str_replace('\\"', '"', json_encode($p->stats($g)));
    $cnt = function (string $k) use ($js) { preg_match_all('/"' . $k . '":(\d+)/', $js, $mm); return array_sum(array_map('intval', $mm[1])); };
    $out = [];
    foreach (['q' => 0, 'v' => 1] as $name => $j) {
        $a = $flat($got[$j]); $w = $flat($want[$j]); $sc = max(array_map('abs', $w)); $d = 0.0;
        foreach ($w as $i => $x) $d = max($d, abs($a[$i] - $x));
        $out[] = "d$name " . ($d <= 3e-2 * $sc ? "within BFloat16's rounding" : "DIFFERENT ($d of $sc)");
    }
    printf("mask %s: the plugin's softmax %d, y recomputed %d, scores and dy kept in BFloat16 %d; %s\n", $made ? 'made in the step' : 'an input', $cnt('softmax_fused'), $cnt('softmax_recomputed'), $cnt('scores_bf16'), implode(', ', $out));
}
/* a softmax read by its gradient alone (a loss linear in y): the gradient's statistics are the forward's, which then must run, and before it.
 * They were read unwritten: one element's y (dy - sum(y dy)) not 0, rows of 2 and 3 a hundredth of the reference's */
foreach ([[1], [2], [3], [1, 1], [4, 1], [3, 5], [2, 7], [1, 33]] as $s) {
    $x = new Input('x', DType::Float32, $s); $r = new Input('r', DType::Float32, $s);
    $g = new Graph(['dx' => grad(new Sum(new Mul(new Softmax($x, -1), $r)), ['x' => $x])['x']]);
    $n = array_product($s);
    $vals = ['x' => T(DType::Float32, $s, array_map(fn($i) => sin($i * 0.7 + 0.3), range(0, $n - 1))), 'r' => T(DType::Float32, $s, array_map(fn($i) => cos($i * 1.3 + 0.1) * 0.77, range(0, $n - 1)))];
    $got = $flat((new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']))->compute($g, $vals)[0]); $want = $flat((new Skein\Project(backend: 'reference'))->compute($g, $vals)[0]);
    $d = 0.0; foreach ($want as $i => $v) $d = max($d, abs($got[$i] - $v));
    printf("y read by its gradient alone, %s: %s\n", json_encode($s), $n === 1 ? ($got[0] === 0.0 ? '0, as the reference' : "{$got[0]}, not 0") : ($d <= 1e-6 ? "the reference's" : "DIFFERENT by $d"));
}
?>
--EXPECT--
mask an input: the plugin's softmax 1, y recomputed 1, scores and dy kept in BFloat16 2; dq within BFloat16's rounding, dv within BFloat16's rounding
mask made in the step: the plugin's softmax 1, y recomputed 1, scores and dy kept in BFloat16 2; dq within BFloat16's rounding, dv within BFloat16's rounding
y read by its gradient alone, [1]: 0, as the reference
y read by its gradient alone, [2]: the reference's
y read by its gradient alone, [3]: the reference's
y read by its gradient alone, [1,1]: 0, as the reference
y read by its gradient alone, [4,1]: the reference's
y read by its gradient alone, [3,5]: the reference's
y read by its gradient alone, [2,7]: the reference's
y read by its gradient alone, [1,33]: the reference's
