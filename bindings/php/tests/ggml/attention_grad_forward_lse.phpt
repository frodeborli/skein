--TEST--
ggml-cuda (compiler 4): under autocast (the BFloat16 kernels) attention's gradient reads its forward's result o and the rows' log-sum-exp the
forward kept (as FlashAttention-2's backward): Dr = rowsum(dy o) in one pass, no first pass over the scores again. Causal and not, grouped key
heads, rows past a tile, more keys than queries, head dimensions 64 and 128, a loss's tiny dy: within BFloat16's rounding of the reference's
gradients, the same bits on every run
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, Mul, Permute, Project, Sum};
mt_srand(9);
$f = fn($s, $sc = 1.0) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
$host = fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()));
// [D, causal, Hq, Hk, T, S, the size of dy, rows first: the result permuted back to [B, T, H, D] (a model's join of its heads: the kernel writes that layout)]
foreach ([[64, true, 4, 2, 130, 130, 1.0, false], [64, false, 2, 2, 100, 77, 1.0, false], [128, true, 3, 1, 70, 100, 1.0, false], [64, true, 2, 2, 64, 64, 1e-6, false],
          [64, true, 4, 2, 130, 130, 1.0, true], [64, false, 2, 2, 100, 77, 1.0, true]] as [$D, $causal, $Hq, $Hk, $T, $S, $dsc, $rows]) {
    $v = ['q' => $f([2, $Hq, $T, $D]), 'k' => $f([2, $Hk, $S, $D]), 'v' => $f([2, $Hk, $S, $D]), 'r' => $f($rows ? [2, $T, $Hq, $D] : [2, $Hq, $T, $D], $dsc)];
    $i = [];
    foreach ($v as $k => $t) $i[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $a = new Attention($i['q'], $i['k'], $i['v'], null, null, $causal);
    if ($rows) $a = new Permute($a, [0, 2, 1, 3]);
    $g = new Graph(['o' => $a] + Skein\grad(new Sum(new Mul($a, $i['r'])), ['dq' => $i['q'], 'dk' => $i['k'], 'dv' => $i['v']]));
    $in = array_intersect_key($v, $g->inputs);
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $in));
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'require_kernels' => true]);   /* (the default 'medium': autocast) */
    $got = array_map($host, $p->compute($g, $in));
    $again = array_map($host, $p->compute($g, $in));
    preg_match('/"attn_fw":(\d+)/', json_encode($p->stats($g)), $m);
    $bad = [];
    foreach ($want as $k => $w) {
        $sc = \max(1e-30, \max(array_map('abs', $w))); $dr = 0.0;
        foreach ($w as $e => $x) $dr = \max($dr, \abs($x - $got[$k][$e]));
        if (!($dr <= 2e-2 * $sc)) $bad[] = sprintf('%d from the reference %.2g', $k, $dr / $sc);
    }
    $label = "D=$D causal=" . (int)$causal . " Hq=$Hq Hk=$Hk T=$T S=$S dy=$dsc" . ($rows ? ' rows first' : '');
    echo $label, ': ', ($m[1] ?? '0') === '1' ? "the forward's o and lse read" : 'the scores again', $got === $again ? '' : ', different bits', $bad ? ': ' . implode(', ', $bad) : ", within BFloat16's rounding", "\n";
}
?>
--EXPECT--
D=64 causal=1 Hq=4 Hk=2 T=130 S=130 dy=1: the forward's o and lse read, within BFloat16's rounding
D=64 causal=0 Hq=2 Hk=2 T=100 S=77 dy=1: the forward's o and lse read, within BFloat16's rounding
D=128 causal=1 Hq=3 Hk=1 T=70 S=100 dy=1: the forward's o and lse read, within BFloat16's rounding
D=64 causal=1 Hq=2 Hk=2 T=64 S=64 dy=1.0E-6: the forward's o and lse read, within BFloat16's rounding
D=64 causal=1 Hq=4 Hk=2 T=130 S=130 dy=1 rows first: the forward's o and lse read, within BFloat16's rounding
D=64 causal=0 Hq=2 Hk=2 T=100 S=77 dy=1 rows first: the forward's o and lse read, within BFloat16's rounding
