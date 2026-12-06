--TEST--
ggml (widen round 5): causal attention of several sequences sharing the causal mask (B > 1, keys a multiple of 256: ggml-cuda scans the mask per
sequence) as the reference computes it; ggml-cuda's scan stepped past the mask for the second and later sequences (a fault in a training step,
else values read from whatever lay after it)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, Project};
mt_srand(11);
$f = fn($s) => (new Cast(gfd_rand($s, 1.0), DType::Float32))->compute();
$out = [];
foreach ([[4, 1024], [3, 512]] as [$B, $T]) {
    $v = ['q' => $f([$B, 4, $T, 64]), 'k' => $f([$B, 2, $T, 64]), 'v' => $f([$B, 2, $T, 64])];
    $i = [];
    foreach ($v as $k => $t) $i[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $g = new Graph(['y' => new Attention($i['q'], $i['k'], $i['v'], null, null, true)]);
    $want = gfd_flat((new Project(backend: 'reference'))->compute($g, $v)[0]);
    $sc = max(array_map('abs', $want));
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc') || str_starts_with($d, 'ggml-cpu')) continue;   /* (the GPUs' flash attention; the CPU's is slow at this size) */
        $y = (new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $v)[0];
        $got = gfd_flat($y->buffer->device->hostAccessible ? $y : $y->to(Buffers\CpuDevice::get()));
        $diff = 0.0; $at = 0;
        foreach ($want as $e => $x) if (abs($x - $got[$e]) > $diff) { $diff = abs($x - $got[$e]); $at = $e; }
        if ($diff > 5e-3 * $sc) $out[] = sprintf('%s B=%d T=%d: %.3g at sequence %d', preg_replace('/:\d+$/', '', $d), $B, $T, $diff / $sc, intdiv($at, 4 * $T * 64));
    }
}
echo $out ? implode("\n", $out) : 'every GPU as the reference', "\n";
?>
--EXPECT--
every GPU as the reference
