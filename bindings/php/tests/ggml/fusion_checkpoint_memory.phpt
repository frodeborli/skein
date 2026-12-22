--TEST--
ggml-cuda: fusion does not make a checkpointed training step hold more (compiler round 2): a layer's residual add and the RMS norm that reads it were one kernel of two results, one node the backend holds until the last reader of either: the sum is kept for the backward pass while the norm is read at once. SmolLM2-135M's checkpointed step at 4096 tokens held 5.7 GB fused (7.5 GB before the plan followed the model's order), 3.8 GB not; a group whose results are read far apart was not formed. (compiler round 6) Each result is now a node of its own, such groups are formed, and this step guards two things the old rule hid: a kernel takes its place among the steps from the operands that are computed (a constant written while the kernel was made put every layer's gradients after every layer's recomputation: 762 MB), and a cast or a reshape of a value from outside the group counts as a view unfused (as a kernel's result it is a copy: 8 MB a layer)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = $d; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Arange, Cast, Graph, Input, MatMul, Project, Reshape, RmsNorm, Scan, Silu, Sin, Sum};
$dev = ''; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) { $dev = "ggml:$d"; break; }
[$T, $H, $F, $L] = [2048, 256, 1024, 16];
$det = fn($n, $s, $f) => (new Reshape(new Sin(new Arange(0, $n, 1, DType::Float32) * $f), $s))->compute();
$v = ['x' => $det($T * $H, [$T, $H], 0.37), 'w1' => $det($L * $H * $F, [$L, $H, $F], 0.011), 'w2' => $det($L * $H * $F, [$L, $H, $F], 0.013), 'w3' => $det($L * $F * $H, [$L, $F, $H], 0.017)];
$held = function (string $fuse) use ($v, $dev, $T, $H, $L) {
    putenv("SKEIN_FUSE=$fuse");
    $in = []; foreach ($v as $k => $t) $in[$k] = new Input($k, DType::Float32, $t->shape->toArray());
    $nw = (new Reshape(new Sin(new Arange(0, $H, 1, DType::Float32) * 0.3), [$H]))->compute();
    $bf = fn($e) => new Cast($e, DType::BFloat16);
    $sc = new Scan(function (array $c, callable $row) use ($in, $bf, $nw) {   // a layer: a norm, a gated MLP, the residual add
        $n = new RmsNorm($c['x'], $nw, 1e-6);
        $u = new MatMul($n, $bf($row($in['w1'])));
        $g = new MatMul($n, $bf($row($in['w2'])));
        return [['x' => $c['x'] + new MatMul(new Silu($u) * $g, $bf($row($in['w3'])))], []];
    }, ['x' => $in['x']], $L, checkpoint: true);
    $g = new Graph(Skein\grad(new Sum($sc->carries['x'] * $sc->carries['x']), ['dx' => $in['x'], 'dw1' => $in['w1'], 'dw2' => $in['w2'], 'dw3' => $in['w3']]));
    $p = new Project(backend: 'auto', options: ['devices' => [$dev]]);
    $p->compute($g, $v);
    $pl = $p->placement($g, $v);
    $h = 0; foreach ($pl['ran'] as $k => $r) $h += $r['backend_bytes'] + $pl['stages'][$k]['state'];
    return $h;
};
putenv('SKEIN_FUSE_MEASURE=0');   // (the kernels themselves: every group formed)
$on = $held('1'); $off = $held('0');
if (getenv('SHOW')) printf("unfused %.1f MB, fused %.1f MB\n", $off / 1e6, $on / 1e6);
echo $on <= $off * 1.05 + 2e6 ? "fused holds no more\n" : sprintf("fused holds %.1f MB against %.1f MB unfused\n", $on / 1e6, $off / 1e6);
// (compiler round 4) some of the kernels declined (here: measured slower; a backend that does not claim one is the same): their operations and
// what follows them keep their places among the steps. Made anew they came last in the written order and the step held 720 MB
putenv('SKEIN_FUSE_MEASURE'); putenv('SKEIN_TEST_KERNEL_COST=100 1 fused from 3 operations');
$some = $held('1');
if (getenv('SHOW')) printf("fused, the kernels of 3 operations declined: %.1f MB\n", $some / 1e6);
echo $some <= $off * 1.05 + 2e6 ? "fused with some kernels declined holds no more\n" : sprintf("fused with some kernels declined holds %.1f MB against %.1f MB unfused\n", $some / 1e6, $off / 1e6);
?>
--EXPECT--
fused holds no more
fused with some kernels declined holds no more
