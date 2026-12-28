--TEST--
ggml-cuda (compiler 4): causal attention of many queries (a training step's, keys at least the queries) runs as the plugin's fused kernel, which scales v itself by a power of two (its largest magnitude into Float16's range: no scaled copy of v, no pass to scale the result back), and its gradient likewise: within the reference for keys past the queries, grouped heads, and values far outside Float16's range
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=1G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, Mul, Project, Sum};
mt_srand(13);
$f = fn($s, $sc = 1.0) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
$host = fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()));
// [D, Hq, Hk, T, S, v's scale]
foreach ([[64, 4, 2, 100, 160, 1.0], [64, 2, 2, 130, 130, 1e6], [128, 2, 1, 70, 96, 1e-6]] as [$D, $Hq, $Hk, $T, $S, $vs]) {
    $v = ['q' => $f([2, $Hq, $T, $D]), 'k' => $f([2, $Hk, $S, $D]), 'v' => $f([2, $Hk, $S, $D], $vs), 'r' => $f([2, $Hq, $T, $D])];
    $i = [];
    foreach ($v as $k => $t) $i[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $o = new Attention($i['q'], $i['k'], $i['v'], null, null, true);
    $wrt = $T === $S ? ['dq' => $i['q'], 'dk' => $i['k'], 'dv' => $i['v']] : [];   /* (the fused backward: causal with as many keys as queries) */
    $g = new Graph(['y' => $o] + ($wrt ? Skein\grad(new Sum(new Mul($o, $i['r'])), $wrt) : []));
    if (!$wrt) unset($v['r']);
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
    /* (compiler 4) pinned to the Float16 kernels it was written for, with their powers of two for v and dy: 'high' (Float16 inputs cannot hold v x 1e6;
     * at 'medium' attention runs BFloat16 as FlashAttention under autocast: attention_bf16.phpt) */
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'high');
    $got = array_map($host, $p->compute($g, $v));
    $info = $p->stats($g)['plans'][0]['backend_info'];
    $bad = [];
    foreach ($want as $k => $w) {
        $sc = max(1e-30, max(array_map('abs', $w))); $dr = 0.0;
        foreach ($w as $e => $x) $dr = max($dr, abs($x - $got[$k][$e]));
        if (!($dr <= 5e-3 * $sc)) $bad[] = sprintf('result %s from the reference %.2g', $k, $dr / $sc);
    }
    if (($info['own_nodes'] ?? 0) < 1) $bad[] = 'not the fused kernel';
    printf("D=%d Hq=%d Hk=%d T=%d S=%d v x %g: %s\n", $D, $Hq, $Hk, $T, $S, $vs, $bad ? implode(', ', $bad) : 'the fused kernel, within the reference');
}
?>
--EXPECT--
D=64 Hq=4 Hk=2 T=100 S=160 v x 1: the fused kernel, within the reference
D=64 Hq=2 Hk=2 T=130 S=130 v x 1.0e+6: the fused kernel, within the reference
D=128 Hq=2 Hk=1 T=70 S=96 v x 1.0e-6: the fused kernel, within the reference
