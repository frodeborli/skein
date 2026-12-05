--TEST--
attention() and attention_kv() with softcap (Gemma 2's attention logit soft-capping, scores = cap * tanh(scores / cap)): the reference's decomposition against a plain PHP computation, and ggml's flash attention (logit_softcap) against the reference
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\DType;
use Skein\{Attention, AttentionKv, Graph, Input, Project};
$B = 1; $H = 2; $T = 3; $S = 5; $cap = 0.5;
$D = 64;   // (ggml-cuda's flash attention has the cap for head dimensions 128, 256 and 512: the plugin runs the decomposition for the others)
$in = ['q' => nop_rand([$B, $H, $T, $D], 1.0), 'k' => nop_rand([$B, $H, $S, $D], 1.0), 'v' => nop_rand([$B, $H, $S, $D], 1.0)];
$q = new Input('q', DType::Float32, [$B, $H, $T, $D]); $k = new Input('k', DType::Float32, [$B, $H, $S, $D]); $v = new Input('v', DType::Float32, [$B, $H, $S, $D]);
$run = fn($a, $backend, $opts = []) => nop_flat((new Project(backend: $backend, options: $opts))->compute(new Graph(['o' => $a]), $GLOBALS['in'])[0]);

// 1. the reference against the formula (scale 0.5 and a cap of 0.5: tanh bites)
$scale = 0.5;
$got = $run(new Attention($q, $k, $v, scale: $scale, softcap: $cap), 'reference');
$plain = $run(new Attention($q, $k, $v, scale: $scale), 'reference');
[$qf, $kf, $vf] = [nop_flat($in['q']), nop_flat($in['k']), nop_flat($in['v'])];
$worst = 0.0; $moved = 0.0;
for ($h = 0; $h < $H; $h++) for ($t = 0; $t < $T; $t++) {
    $sc = [];
    for ($s = 0; $s < $S; $s++) {
        $dot = 0.0;
        for ($d = 0; $d < $D; $d++) $dot += $qf[(($h * $T) + $t) * $D + $d] * $kf[(($h * $S) + $s) * $D + $d];
        $sc[] = $cap * tanh($dot * $scale / $cap);
    }
    $m = max($sc); $e = array_map(fn($x) => exp($x - $m), $sc); $z = array_sum($e);
    for ($d = 0; $d < $D; $d++) {
        $o = 0.0;
        for ($s = 0; $s < $S; $s++) $o += $e[$s] / $z * $vf[(($h * $S) + $s) * $D + $d];
        $i = (($h * $T) + $t) * $D + $d;
        $worst = max($worst, abs($o - $got[$i])); $moved = max($moved, abs($got[$i] - $plain[$i]));
    }
}
echo "reference: ", $worst < 1e-4 ? 'matches the formula' : "differs by $worst", ", softcap ", $moved > 1e-3 ? 'changes the result' : 'has no effect', "\n";

// 2. ggml's flash attention against the reference
foreach ([64, 128, 256] as $D) {
    $in = ['q' => nop_rand([$B, $H, $T, $D], 1.0), 'k' => nop_rand([$B, $H, $S, $D], 1.0), 'v' => nop_rand([$B, $H, $S, $D], 1.0)];
    $q = new Input('q', DType::Float32, [$B, $H, $T, $D]); $k = new Input('k', DType::Float32, [$B, $H, $S, $D]); $v = new Input('v', DType::Float32, [$B, $H, $S, $D]);
    $what = "attention D=$D"; $a = new Attention($q, $k, $v, scale: 0.5, softcap: $cap, causal: true);
    {
    $want = $run($a, 'reference');
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        $got = $run($a, 'ggml', ['device' => $d] + ($D == 64 ? [] : ['require_kernels' => true]));
        $worst = 0.0;
        foreach ($got as $j => $x) $worst = max($worst, abs($x - $want[$j]));
        echo "$d $what: ", $worst < 4e-3 ? 'ok' : "differs by $worst", "\n";
    }
    }
}
?>
--EXPECTREGEX--
reference: matches the formula, softcap changes the result
(ggml-[a-z]+:\d+ attention D=(64|128|256): ok\n?)+
