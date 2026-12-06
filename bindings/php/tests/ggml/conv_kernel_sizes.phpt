--TEST--
ggml-cuda: causal_conv1d of kernel sizes ggml-cuda's ssm_conv does not take (6, 7, 8: LFM3's is 7; it asserts), the taps made one of its sizes with zero taps: equal to the reference (archs round 5)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip no ggml-cuda device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\DType;
use Skein\{Graph, Input, Project, CausalConv1d};
$bytes = fn($t) => array_values(array_map('floatval', (function ($t) { $f = []; foreach ($t->jsonSerialize() as $a) $f = array_merge($f, is_array($a) ? array_merge(...array_map(fn($r) => is_array($r) ? $r : [$r], $a)) : [$a]); return $f; })($t)));
$flat = function ($t) use (&$flat) { $o = []; array_walk_recursive($t, function ($v) use (&$o) { $o[] = (float)$v; }); return $o; };
foreach (array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')) as $name) {
    $bad = 0; $n = 0;
    foreach ([6, 7, 8, 11] as $K) foreach ([1, 5] as $T) foreach ([false, true] as $silu) {
        $C = 128;
        mt_srand(3 + $K + $T);
        $in = ['x' => nop_rand([1, $T, $C], 1.0), 's' => nop_rand([1, $C, $K - 1], 1.0), 'w' => nop_rand([$C, $K], 0.5)];
        $I = ['x' => new Input('x', DType::Float32, [1, $T, $C]), 's' => new Input('s', DType::Float32, [1, $C, $K - 1]), 'w' => new Input('w', DType::Float32, [$C, $K])];
        $c = new CausalConv1d($I['x'], $I['s'], $I['w'], $silu);
        $g = new Graph(['y' => $c, 'state' => $c->state]);
        $res = [];
        foreach ([['ggml', ['device' => $name]], ['reference', []]] as [$be, $opts]) {
            $res[$be] = array_map(fn($t) => $flat($t->jsonSerialize()), (new Project(backend: $be, options: $opts))->compute($g, $in));
        }
        $d = 0.0;
        foreach ([0, 1] as $r) foreach ($res['ggml'][$r] as $i => $v) $d = max($d, abs($v - $res['reference'][$r][$i]));
        $n++;
        if (!($d < 1e-4)) { $bad++; printf("%s K %d T %d silu %d: max difference %g\n", $name, $K, $T, $silu, $d); }
    }
    printf("%s: %d cases, %d wrong\n", $name, $n, $bad);
}
?>
--EXPECTREGEX--
(ggml-cuda:\d+: 16 cases, 0 wrong\n?)+
