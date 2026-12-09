--TEST--
ggml (archs round 14): attention and its gradient with values (v) far outside Float16's range, 1e5 (past 65504) and 1e-6 (among its subnormals), at matmul precisions 'medium' and 'high' on every ggml device whose kernels stage them as Float16 (ggml-cuda's flash attention and the plugin's own kernels, ggml-vulkan's products): finite, and within 5e-3 of the reference's result in norm. The plugin scales v per sample and the result back. Causal and not, with grouped key heads
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../vision.inc';
use Buffers\DType;
use Skein\{Attention, Graph, Input, Mul, Sum};

$ref = new Skein\Project(backend: 'reference');
$bad = 0; $n = 0;
foreach ([true, false] as $causal) foreach ([1e5, 1e-6] as $sv) foreach ([false, true] as $grad) {
    $B = 1; $H = 4; $Hk = 2; $T = 70; $S = 70; $D = 64;
    $in = ['q' => vis_rand([$B, $H, $T, $D], 1.0), 'k' => vis_rand([$B, $Hk, $S, $D], 1.0), 'v' => vis_rand([$B, $Hk, $S, $D], $sv), 'r' => vis_rand([$B, $H, $T, $D], 1.0)];
    $I = [];
    foreach ($in as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $att = new Attention($I['q'], $I['k'], $I['v'], null, null, $causal);
    $g = $grad ? new Graph(Skein\grad(new Sum(new Mul($att, $I['r'])), ['dq' => $I['q'], 'dk' => $I['k'], 'dv' => $I['v']])) : new Graph(['y' => $att]);
    $inp = array_intersect_key($in, $g->inputs);
    $want = array_map('vis_flat', $ref->compute($g, $inp));
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc') || str_starts_with($d, 'ggml-cpu')) continue;
        foreach (['medium', 'high'] as $prec) {
            $n++;
            $out = (new Skein\Project(backend: 'ggml', matmulPrecision: $prec, options: ['device' => $d]))->compute($g, $inp);
            $worst = 0.0;
            foreach ($out as $name => $t) {
                $got = vis_flat($t);
                /* norm-wise: ||got - want|| / (||want|| + a floor of the result's size), never an element's error over a near-zero element */
                $dd = 0.0; $nn = 0.0;
                foreach ($got as $j => $v) { if (!is_finite($v)) { $dd = INF; break; } $dd += ($v - $want[$name][$j]) ** 2; $nn += $want[$name][$j] ** 2; }
                $worst = max($worst, sqrt($dd) / (sqrt($nn) + 1e-30));
            }
            if (!($worst <= 5e-3)) { $bad++; printf("%s %s causal=%d v*%g grad=%d: %s\n", $d, $prec, $causal, $sv, $grad, is_finite($worst) ? sprintf('%.3g of the reference\'s norm', $worst) : 'inf or NaN'); }
        }
    }
}
echo $bad ? "$bad of $n attention cases out of range" . vis_seed() . "\n" : "every attention case within range\n";
?>
--EXPECT--
every attention case within range
