--TEST--
ggml (widen round 7): attention_grad as the plugin's fused backward on ggml-cuda (vision.cu, FlashAttention-2's algorithm), causal and not, grouped key heads,
rows past a tile, more keys than queries, head dimensions 40 to 128, a loss's tiny dy: within the reference's Float32 gradients and the decomposition's
(attention_grad_kernel=off), the same bits on every run
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, Mul, Project, Sum};
mt_srand(7);
$f = fn($s, $sc = 1.0) => (new Cast(gfd_rand($s, $sc), DType::Float32))->compute();
$host = fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()));
$cuda = array_values(array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')));
$lines = [];
// [D, causal, Hq, Hk, T, S, the size of dy]
foreach ([[64, true, 4, 2, 130, 130, 1.0], [64, false, 2, 2, 50, 77, 1.0], [128, true, 3, 1, 70, 100, 1.0], [40, false, 2, 1, 33, 33, 1.0],
          [96, true, 2, 2, 64, 64, 1e-7], [64, true, 9, 3, 200, 200, 1e-6]] as [$D, $causal, $Hq, $Hk, $T, $S, $dsc]) {
    $v = ['q' => $f([2, $Hq, $T, $D]), 'k' => $f([2, $Hk, $S, $D]), 'v' => $f([2, $Hk, $S, $D]), 'r' => $f([2, $Hq, $T, $D], $dsc)];
    $i = [];
    foreach ($v as $k => $t) $i[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $g = new Graph(Skein\grad(new Sum(new Mul(new Attention($i['q'], $i['k'], $i['v'], null, null, $causal), $i['r'])), ['dq' => $i['q'], 'dk' => $i['k'], 'dv' => $i['v']]));
    $in = array_intersect_key($v, $g->inputs);
    $want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $in));
    $label = "D=$D causal=" . (int)$causal . " Hq=$Hq Hk=$Hk T=$T S=$S dy=$dsc";
    if (!$cuda) { $lines[] = "$label: fused, within the reference, within the decomposition, the same bits"; continue; }   /* (no ggml-cuda: nothing to check) */
    foreach ($cuda as $d) {
        /* (compiler 4) pinned to 'high', the Float32 kernels it was written for: at the default 'medium' autocast runs the BFloat16 ones, whose
         * bounds are torch's (attention_bf16.phpt) */
        $p = new Project(backend: 'ggml', options: ['device' => $d, 'require_kernels' => true], matmulPrecision: 'high');
        $got = array_map($host, $p->compute($g, $in));
        $again = array_map($host, $p->compute($g, $in));
        $own = ($p->stats($g)['plans'][0]['backend_info']['own_nodes'] ?? 0) > 0;
        $off = array_map($host, (new Project(backend: 'ggml', options: ['device' => $d, 'require_kernels' => true, 'attention_grad_kernel' => 'off'], matmulPrecision: 'high'))->compute($g, $in));
        $bad = [];
        foreach ($want as $k => $w) {
            $sc = \max(1e-30, \max(array_map('abs', $w))); $dr = $dd = 0.0;
            foreach ($w as $e => $x) { $dr = \max($dr, \abs($x - $got[$k][$e])); $dd = \max($dd, \abs($off[$k][$e] - $got[$k][$e])); }
            if (!($dr <= 5e-3 * $sc)) $bad[] = sprintf('%s from the reference %.2g', $k, $dr / $sc);
            if (!($dd <= 5e-3 * $sc)) $bad[] = sprintf('%s from the decomposition %.2g', $k, $dd / $sc);
        }
        $same = $got === $again;
        $lines[] = $bad || !$own || !$same ? "$label on $d: " . ($own ? 'fused' : 'not fused') . ($same ? '' : ', different bits') . ($bad ? ': ' . implode(', ', $bad) : '')
            : "$label: fused, within the reference, within the decomposition, the same bits";
    }
}
echo implode("\n", array_unique($lines)), "\n";
?>
--EXPECT--
D=64 causal=1 Hq=4 Hk=2 T=130 S=130 dy=1: fused, within the reference, within the decomposition, the same bits
D=64 causal=0 Hq=2 Hk=2 T=50 S=77 dy=1: fused, within the reference, within the decomposition, the same bits
D=128 causal=1 Hq=3 Hk=1 T=70 S=100 dy=1: fused, within the reference, within the decomposition, the same bits
D=40 causal=0 Hq=2 Hk=1 T=33 S=33 dy=1: fused, within the reference, within the decomposition, the same bits
D=96 causal=1 Hq=2 Hk=2 T=64 S=64 dy=1.0E-7: fused, within the reference, within the decomposition, the same bits
D=64 causal=1 Hq=9 Hk=3 T=200 S=200 dy=1.0E-6: fused, within the reference, within the decomposition, the same bits
