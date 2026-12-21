--TEST--
ggml: fusion leaves the steps the backend computes inside an operation of its own (compiler round 4, sk_backend.own_steps). skein-std's Argmax is written with max, equal and where, and ggml computes it in one pass (on ggml-cuda together with the product before it: a model's output head under greedy decoding); fused, its max and equal became generated kernels over the whole vocabulary and the head ran step by step (a decode step of 16 rows of Qwen3-0.6B: 6.3 ms, 4.2 without fusion). The argmax of several rows forms no kernel, and the other operations of the graph still do
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--ENV--
SKEIN_FUSE=1
SKEIN_FUSE_MEASURE=0
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Arange, Cast, Equal, Max, Clamp, Mul, Neg, Reshape, Sigmoid, Where};
// skein-std's Argmax: the first largest, and for a row with a NaN the first NaN
function first($x, int $n) { $idx = new Reshape(new Arange(0, $n, 1, DType::Int32), [1, $n]); return new Cast(new Neg(new Max(new Neg(new Where(new Equal($x, new Max($x, -1, true)), $idx, $n)), -1)), DType::Int64); }
function am($x, int $n) { $r = first($x, $n); return new Where(new Equal($r, $n), first(new Cast(new Equal(new Cast(new Equal($x, $x), DType::Bool), false), DType::Float32), $n), $r); }
$B = 4; $N = 5000;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$x = new Input('x', DType::Float32, [$B, $N]);
$in = ['x' => $T32(array_map(fn($i) => sin($i * 0.7310001) + 0.3 * cos($i * 0.0173), range(0, $B * $N - 1)), [$B, $N])];
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$ids = fn($t) => array_values(unpack('q*', $t->to(CpuDevice::get())->buffer->toString()));
$kernels = function (Project $p, Graph $g) { $k = 0; foreach ($p->stats($g)['plans'] as $pl) $k = max($k, $pl['backend_info']['gen_kernels'] ?? 0); return $k; };
// the argmax alone: its steps are ggml's
$g = new Graph(['i' => am(new Clamp($x, -0.5, 0.5), $N)]);   // (one operation before it: no group of its own; with the argmax's max and equal it was one)
$ref = $ids((new Project(backend: 'reference'))->compute($g, $in)[0]);
$p = new Project(backend: 'ggml', options: ['device' => $cuda]);
$out = $ids($p->compute($g, $in)[0]);
echo "argmax of $B rows of $N: ", $kernels($p, $g), " generated kernels", $out === $ref ? ', the reference\'s indices' : ', ' . json_encode($out) . ' not ' . json_encode($ref), "\n";
// with element-wise operations before it: those are a kernel, the argmax is not
$g = new Graph(['i' => am(new Mul(new Clamp($x, -0.5, 0.5), new Sigmoid(new Add($x, 0.5))), $N)]);
$ref = $ids((new Project(backend: 'reference'))->compute($g, $in)[0]);
$p = new Project(backend: 'ggml', options: ['device' => $cuda]);
$out = $ids($p->compute($g, $in)[0]);
$own = 0; foreach ($p->stats($g)['plans'] as $pl) $own = max($own, $pl['backend_info']['own_nodes'] ?? 0);
echo "with operations before it: ", $kernels($p, $g), " generated kernel, ", $own - $kernels($p, $g), " operation of ggml's own for the argmax", $out === $ref ? ', the reference\'s indices' : ', ' . json_encode($out) . ' not ' . json_encode($ref), "\n";
?>
--EXPECT--
argmax of 4 rows of 5000: 0 generated kernels, the reference's indices
with operations before it: 1 generated kernel, 1 operation of ggml's own for the argmax, the reference's indices
