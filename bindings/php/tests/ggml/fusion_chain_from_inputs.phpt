--TEST--
ggml-cuda: a chain of element-wise operations that starts at the graph's inputs is one generated kernel (compiler round 3). Two things kept it from being one: a graph of primitives only (no named operation) was never fused on one device (and was, placed over that device alone); and the fusion's memory rule charged the group for holding its operands until the kernel, though the graph's inputs, weights and constants are held whenever they are read: tanh(x) + r, a gate and a softmax formed no kernel at all. Both graphs, on one device and placed over it: one kernel, the reference backend's values
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Mul, Sigmoid, Softmax, Tanh};
$H = 384; $T = 5;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$x = new Input('x', DType::Float32, [1, $T, $H]); $r = new Input('r', DType::Float32, [1, $T, $H]);
$w = $T32(array_map(fn($i) => 1.0 + sin($i * 0.3) / 4, range(0, $H - 1)), [$H]);   // (a weight read first too)
$u = new Add(new Mul(new Tanh($x), $w), $r);
$gate = new Mul($u, new Sigmoid(new Mul($u, 1.702)));
$in = ['x' => $T32(array_map(fn($i) => sin($i * 0.731), range(0, $T * $H - 1)), [1, $T, $H]), 'r' => $T32(array_map(fn($i) => cos($i * 0.37), range(0, $T * $H - 1)), [1, $T, $H])];
$host = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
foreach (['primitives only' => $gate, 'with a softmax' => new Softmax($gate, -1)] as $what => $e) {
    $g = new Graph(['y' => $e]);
    $ref = $host((new Project(backend: 'reference'))->compute($g, $in)[0]);
    foreach (['one device' => new Project(backend: 'ggml', options: ['device' => $cuda]), 'placed' => new Project(backend: 'auto', options: ['devices' => ["ggml:$cuda"]])] as $how => $p) {
        $out = $host($p->compute($g, $in)[0]);
        $k = 0; foreach ($p->stats($g)['plans'] as $pl) { $k = max($k, $pl['backend_info']['gen_kernels'] ?? 0); foreach ($pl['stage_info'] ?? [] as $s) $k = max($k, $s['gen_kernels'] ?? 0); }
        $m = 0.0; foreach ($out as $i => $v) $m = max($m, abs($v - $ref[$i]) / max(1.0, abs($ref[$i])));
        echo "$what, $how: $k generated kernel", $k === 1 ? '' : 's', $m <= 2e-5 ? ', as the reference' : ", $m from the reference", "\n";
    }
}
?>
--EXPECT--
primitives only, one device: 1 generated kernel, as the reference
primitives only, placed: 1 generated kernel, as the reference
with a softmax, one device: 1 generated kernel, as the reference
with a softmax, placed: 1 generated kernel, as the reference
