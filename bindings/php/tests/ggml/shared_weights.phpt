--TEST--
ggml: two plans over the same captured weights use one copy of them on the device (a model's step with and without its logits), also when ggml splits the weights' memory into several buffers
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--ENV--
GGML_VK_FORCE_MAX_ALLOCATION_SIZE=262144
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{MatMul, Permute, Silu, Sum};
mt_srand(3);
$w = [];
for ($i = 0; $i < 6; $i++) $w[] = Buffer::fromString(nop_rand([128, 128], 0.1)->buffer->toString(), false)->view(DType::Float32, [128, 128]);   // read-only: weights
$x = new Input('x', DType::Float32, [1, 128]);
$h = $x;
foreach ($w as $m) $h = new Silu(new MatMul($h, new Permute($m, [1, 0])));
$in = ['x' => nop_rand([1, 128])];
$a = new Graph(['y' => $h]);
$b = new Graph(['y' => $h, 's' => new Sum($h, -1, true)]);
$want = nop_flat((new Project(backend: 'reference'))->compute($a, $in)[0]);
foreach (Skein\backends()['ggml'] as $name) {
    $ya = nop_flat((new Project(backend: 'ggml', options: ['device' => $name]))->compute($a, $in)[0]);
    $yb = nop_flat((new Project(backend: 'ggml', options: ['device' => $name]))->compute($b, $in)[0]);
    $ya2 = nop_flat((new Project(backend: 'ggml', options: ['device' => $name]))->compute($a, $in)[0]);
    $d = 0; foreach ($want as $i => $v) $d = max($d, abs($v - $ya[$i]), abs($v - $yb[$i]), abs($v - $ya2[$i]));
    echo $name, ': ', $d < 1e-4 ? 'both plans as the reference' : "differ by $d", "\n";
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+: both plans as the reference\n?)+
