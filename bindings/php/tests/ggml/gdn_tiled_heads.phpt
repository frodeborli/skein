--TEST--
ggml (ternary round 2): a gated delta rule whose key heads the graph tiles over the value heads (q and k each a concat of copies of 16 heads, value head j reading key head j mod 16: Qwen3.5's GGUF order) gets ggml the 16 heads, ggml's own order; on ggml-cuda its chunked tensor-core path for 64 tokens or more (gated-delta-net-mma.cu: 16 key heads only), which the 48 repeated heads never reached (the 27B's prefill ran the per-token kernel). Outputs and state as the reference backend's for 48 value heads, dk = dv = 128, 1, 64 and 80 tokens; the same rule with the key heads given as 48 inputs computes as well, and on ggml-cuda at 64 tokens or more by the other kernel (other bits)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Concat, Exp, GatedDeltaRule, Neg, Sigmoid};

$hk = 16; $hv = 48; $d = 128;
$out = [];
foreach ([1, 64, 80] as $T) {
    mt_srand(7 + $T);
    $in = ['q' => nop_rand([1, $T, $hk, $d], 0.5), 'k' => nop_rand([1, $T, $hk, $d], 0.5), 'v' => nop_rand([1, $T, $hv, $d]), 'g' => nop_rand([1, $T, $hv], 0.5),
           'b' => nop_rand([1, $T, $hv], 0.5), 's' => nop_rand([1, $hv, $d, $d], 0.1)];
    $I = [];
    foreach ($in as $n => $t) $I[$n] = new Input($n, DType::Float32, $t->shape->toArray());
    $rule = fn($q, $k) => array_values((new GatedDeltaRule($q, $k, $I['v'], new Neg(new Exp($I['g'])), new Sigmoid($I['b']), $I['s']))->results);
    [$o, $s] = $rule(new Concat(array_fill(0, 3, $I['q']), 2), new Concat(array_fill(0, 3, $I['k']), 2));   // (tiled: value head j reads key head j mod 16)
    $tiled = new Graph(['o' => $o, 's' => $s]);
    $Q = new Input('q48', DType::Float32, [1, $T, $hv, $d]); $K = new Input('k48', DType::Float32, [1, $T, $hv, $d]);
    [$o2, $s2] = $rule($Q, $K);
    $given = new Graph(['o' => $o2, 's' => $s2]);
    $rep = fn($t) => (new Concat(array_fill(0, 3, $t), 2))->compute();
    $in48 = ['q48' => $rep($in['q']), 'k48' => $rep($in['k'])] + array_diff_key($in, ['q' => 1, 'k' => 1]);
    $want = array_map('nop_flat', (new Project(backend: 'reference'))->compute($tiled, $in));
    $bad = [];
    foreach (Skein\backends()['ggml'] as $dev) {
        $p = new Project(backend: 'ggml', options: ['device' => $dev]);
        $a = array_map('nop_flat', $p->compute($tiled, $in));
        $b = array_map('nop_flat', $p->compute($given, $in48));
        foreach (['tiled' => $a, 'given' => $b] as $how => $got)
            foreach ([0 => 'outputs', 1 => 'state'] as $j => $what) {
                $m = max(array_map('abs', $want[$j])); $e = 0.0;
                foreach ($want[$j] as $x => $w) $e = max($e, abs($w - $got[$j][$x]));
                if ($e > 1e-4 * $m) $bad[] = "$dev $how $what differ by $e (largest $m)";
            }
        if ($dev === 'ggml-cuda:0' && $T >= 64 && $a[0] === $b[0]) $bad[] = "$dev: the tiled rule's bits are the 48 given heads' (the same kernel)";
    }
    $out[] = "T=$T: " . ($bad ? implode('; ', $bad) : 'as the reference on every device');
}
echo implode("\n", $out), "\n";
?>
--EXPECT--
T=1: as the reference on every device
T=64: as the reference on every device
T=80: as the reference on every device
