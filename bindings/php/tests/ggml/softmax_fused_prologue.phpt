--TEST--
ggml-cuda (compiler 4): softmax runs as one kernel with what made its operand in its prologue (a widening of BFloat16, a product with one value,
a mask broadcast over the rows): an attention written out, its scores a product (BFloat16 under autocast, Float32 at 'highest'). Values as the
reference's, a mask over the leading or a middle dimension, odd widths; a row masked to -inf everywhere: NaN (as PyTorch's), a row masked to
-1e4: uniform. The gradient from y also, its y recomputed from the scores and the rows' max and sum (as torch.compile's backward); autocast's
scores and the gradient's dy (BFloat16 products read in Float32) kept in BFloat16, as torch's bmm writes them, not in Float32; the
gradient's dx cast to BFloat16 and times the scale (autocast's order) for the products in the kernel's epilogue.
Rows of 840 (8 values a lane) and 833 (one)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip no ggml-cuda device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\{CpuDevice, DType};
use Skein\{Add, Cast, Graph, Input, MatMul, Mul, Softmax, Sum};
use function Skein\grad;

$flat = function ($t) { $a = ($t->buffer->device->hostAccessible ? $t : $t->to(CpuDevice::get()))->toArray(); $f = []; array_walk_recursive($a, function ($v) use (&$f) { $f[] = $v; }); return $f; };
/* (a training step's softmax, its gradient read from its result, is the plugin's, whatever its rows: before, a generated kernel took the
 * small ones with their operand's passes, fused 0 here. Compiler 4: the gradient and the widening of its dy are the plugin's own steps too
 * (softmax_grad_own_step.phpt), so vis_softmax_grad recomputes y at every shape: before, a generated kernel took the small ones' gradients,
 * recomputed 0 here) */
foreach ([[[3, 5, 9], [1, 5, 9], 'medium'], [[2, 320, 833], [2, 1, 833], 'highest'], [[2, 2, 160, 840], [1, 2, 1, 840], 'medium'], [[2, 2, 160, 840], [1, 2, 1, 840], 'highest'], [[2, 2, 160, 833], [1, 2, 1, 833], 'medium'], [[2, 3, 7, 41], [1, 3, 7, 41], 'medium'], [[3, 2, 5, 9], [3, 1, 1, 9], 'highest'], [[2, 3, 160, 840], [2, 1, 160, 840], 'medium']] as [$shape, $ms, $prec]) {
    $n = array_product($shape); $nm = array_product($ms); $C = end($shape); $D = 8;
    $qs = $shape; $qs[count($qs) - 1] = $D; $ks = $shape; $ks[count($ks) - 2] = $D;
    $qv = array_map(fn($i) => sin($i * 0.71), range(0, array_product($qs) - 1)); $kv = array_map(fn($i) => cos($i * 0.53) * 1.5, range(0, array_product($ks) - 1));
    $mv = array_map(fn($i) => $i < $C ? -INF : ($i < 2 * $C ? -1e4 : ($i % 3 === 0 ? -1e4 : 0.0)), range(0, $nm - 1));   /* (row 0 of the mask: -inf, row 1: -1e4) */
    $rv = array_map(fn($i) => cos($i * 0.37), range(0, $n - 1));
    $q = new Input('q', DType::Float32, $qs); $k = new Input('k', DType::Float32, $ks); $m = new Input('m', DType::Float32, $ms); $r = new Input('r', DType::Float32, $shape);
    $q16 = $prec === 'highest' ? $q : new Cast($q, DType::BFloat16); $k16 = $prec === 'highest' ? $k : new Cast($k, DType::BFloat16);   /* (autocast's: BFloat16 operands, a BFloat16 product) */
    $y = new Softmax(new Add(new Mul(new MatMul($q16, $k16), 0.125), $m), -1);
    $gr = grad(new Sum(new Mul($y, $r)), ['q' => $q]);
    $g = new Graph(['y' => $y, 'dq' => $gr['q']]);
    $vals = ['q' => T(DType::Float32, $qs, $qv), 'k' => T(DType::Float32, $ks, $kv), 'm' => T(DType::Float32, $ms, $mv), 'r' => T(DType::Float32, $shape, $rv)];
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: $prec);
    $got = $p->compute($g, $vals); $want = (new Skein\Project(backend: 'reference'))->compute($g, $vals);
    preg_match_all('/"softmax_fused":(\d+)/', str_replace('\\"', '"', json_encode($p->stats($g))), $fm); $fused = array_sum(array_map('intval', $fm[1]));
    preg_match_all('/"softmax_recomputed":(\d+)/', str_replace('\\"', '"', json_encode($p->stats($g))), $rm); $rec = array_sum(array_map('intval', $rm[1]));
    $out = [];
    $tol = $prec === 'highest' ? 1e-4 : 3e-2;
    foreach (['y' => 0, 'dq' => 1] as $name => $j) {
        $a = $flat($got[$j]); $w = $flat($want[$j]); $bad = 0; $nan = 0; $wnan = 0;
        foreach ($w as $i => $v) {
            if (is_nan($v)) { $wnan++; $nan += (int)is_nan($a[$i]); continue; }
            $bad += (int)!(abs($a[$i] - $v) <= $tol * (0.05 + abs($v)));
        }
        $out[] = "$name " . ($bad ? "$bad DIFFERENT" : "the reference's") . ", NaN $nan of the reference's $wnan";
    }
    printf("%s %s, mask %s: fused %d, y recomputed in the gradient %d; %s\n", json_encode($shape), $prec, json_encode($ms), $fused, $rec, implode('; ', $out));
}
/* autocast's attention: y read by a product (through its BFloat16 cast) and by its gradient only: y written in BFloat16 alone */
foreach ([[[2, 2, 160, 840], [1, 2, 1, 840]], [[2, 2, 160, 833], [1, 2, 1, 833]]] as [$shape, $ms]) {
    $n = array_product($shape); $C = end($shape); $D = 8;
    $qs = $shape; $qs[3] = $D; $ks = $shape; $ks[2] = $D; $vs = $shape; $vs[2] = $C; $vs[3] = $D;
    $f = fn(array $s, float $a) => T(DType::Float32, $s, array_map(fn($i) => sin($i * $a), range(0, array_product($s) - 1)));
    $mv = array_map(fn($i) => $i % 5 === 0 ? -1e4 : 0.0, range(0, array_product($ms) - 1));
    $q = new Input('q', DType::Float32, $qs); $k = new Input('k', DType::Float32, $ks); $vv = new Input('v', DType::Float32, $vs); $m = new Input('m', DType::Float32, $ms);
    $y = new Softmax(new Add(new Mul(new MatMul(new Cast($q, DType::BFloat16), new Cast($k, DType::BFloat16)), 0.125), $m), -1);
    $o = new MatMul(new Cast($y, DType::BFloat16), new Cast($vv, DType::BFloat16));   /* (as autocast writes the product) */
    $g = new Graph(grad(new Sum(new Mul($o, $o)), ['q' => $q, 'v' => $vv]));
    $vals = ['q' => $f($qs, 0.71), 'k' => $f($ks, 0.53), 'v' => $f($vs, 0.29), 'm' => T(DType::Float32, $ms, $mv)];
    $p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $got = $p->compute($g, $vals); $want = (new Skein\Project(backend: 'reference'))->compute($g, $vals);
    $js = str_replace('\\"', '"', json_encode($p->stats($g)));
    $cnt = function (string $k) use ($js) { preg_match_all('/"' . $k . '":(\d+)/', $js, $mm); return array_sum(array_map('intval', $mm[1])); };
    $out = [];
    foreach (['q' => 0, 'v' => 1] as $name => $j) {
        $a = $flat($got[$j]); $w = $flat($want[$j]); $sc = max(array_map('abs', $w)); $d = 0.0;
        foreach ($w as $i => $x) $d = max($d, abs($a[$i] - $x));
        $out[] = "d$name " . ($d <= 3e-2 * $sc ? "within BFloat16's rounding of the reference's" : "DIFFERENT ($d of $sc)");
    }
    printf("%s, y read by a product: fused %d, recomputed %d, scores and dy kept in BFloat16 %d, y in BFloat16 alone %d, dx written in BFloat16 %d and scaled %d by the kernel; %s\n", json_encode($shape), $cnt('softmax_fused'), $cnt('softmax_recomputed'), $cnt('scores_bf16'), $cnt('softmax_bf16_only'), $cnt('epilogue_narrows'), $cnt('epilogue_scales'), implode('; ', $out));
}
?>
--EXPECT--
[3,5,9] medium, mask [1,5,9]: fused 1, y recomputed in the gradient 1; y the reference's, NaN 27 of the reference's 27; dq the reference's, NaN 24 of the reference's 24
[2,320,833] highest, mask [2,1,833]: fused 1, y recomputed in the gradient 1; y the reference's, NaN 266560 of the reference's 266560; dq the reference's, NaN 2560 of the reference's 2560
[2,2,160,840] medium, mask [1,2,1,840]: fused 1, y recomputed in the gradient 1; y the reference's, NaN 268800 of the reference's 268800; dq the reference's, NaN 2560 of the reference's 2560
[2,2,160,840] highest, mask [1,2,1,840]: fused 1, y recomputed in the gradient 1; y the reference's, NaN 268800 of the reference's 268800; dq the reference's, NaN 2560 of the reference's 2560
[2,2,160,833] medium, mask [1,2,1,833]: fused 1, y recomputed in the gradient 1; y the reference's, NaN 266560 of the reference's 266560; dq the reference's, NaN 2560 of the reference's 2560
[2,3,7,41] medium, mask [1,3,7,41]: fused 1, y recomputed in the gradient 1; y the reference's, NaN 82 of the reference's 82; dq the reference's, NaN 16 of the reference's 16
[3,2,5,9] highest, mask [3,1,1,9]: fused 1, y recomputed in the gradient 1; y the reference's, NaN 90 of the reference's 90; dq the reference's, NaN 80 of the reference's 80
[2,3,160,840] medium, mask [2,1,160,840]: fused 1, y recomputed in the gradient 1; y the reference's, NaN 2520 of the reference's 2520; dq the reference's, NaN 24 of the reference's 24
[2,2,160,840], y read by a product: fused 1, recomputed 1, scores and dy kept in BFloat16 2, y in BFloat16 alone 1, dx written in BFloat16 1 and scaled 1 by the kernel; dq within BFloat16's rounding of the reference's; dv within BFloat16's rounding of the reference's
[2,2,160,833], y read by a product: fused 1, recomputed 1, scores and dy kept in BFloat16 2, y in BFloat16 alone 1, dx written in BFloat16 1 and scaled 1 by the kernel; dq within BFloat16's rounding of the reference's; dv within BFloat16's rounding of the reference's
