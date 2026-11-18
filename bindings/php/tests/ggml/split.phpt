--TEST--
ggml-cuda and ggml-vulkan on one card: tensors move between the two devices, a placement writes its results into the other device's memory, and a placement over both computes as the reference backend (it was ggml with the onnxruntime plugin until round 37)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml']) || !in_array('ggml-cuda:0', Skein\backends()['ggml'], true) || !in_array('ggml-vulkan:0', Skein\backends()['ggml'], true)) die('skip needs the ggml plugin with ggml-cuda:0 and ggml-vulkan:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, RmsNorm, Silu};
$cuda = new Skein\ggml\Device('ggml-cuda:0');
$vk = new Skein\ggml\Device('ggml-vulkan:0');
$t = Buffer::fromString(pack('g*', 1, -2, 3.5, 4))->view(DType::Float32, [2, 2]);
$back = fn($x) => json_encode(array_values(unpack('g*', $x->to(CpuDevice::get())->buffer->toString())));
echo "cuda -> ggml-vulkan: ", $back($t->to($cuda)->to($vk)), "\n";
echo "ggml-vulkan -> cuda: ", $back($t->to($vk)->to($cuda)), "\n";

$x = new Input('x', DType::Float32, [4, 64]);
$w = (new Cast(Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i) / 8, range(1, 64 * 64))))->view(DType::Float32, [64, 64]), DType::Float32))->compute();
$h = $x;
for ($i = 0; $i < 6; $i++) $h = new Silu(new MatMul(new RmsNorm($h, null, 1e-6), $w));
$g = new Graph(['y' => $h]);
$in = ['x' => Buffer::fromString(pack('g*', ...array_map(fn($i) => cos($i), range(1, 256))))->view(DType::Float32, [4, 64])];
$want = $back((new Project(backend: 'reference'))->compute($g, $in)[0]);
$near = function (string $a, string $b): string { $a = json_decode($a); $b = json_decode($b); $d = 0; foreach ($a as $i => $v) $d = max($d, abs($v - $b[$i])); return $d < 2e-3 ? 'as the reference' : "differs by $d"; };   // (ggml-cuda's Float32 products: matmul precision 'high', TF32)

$dst = Buffer::fromString(str_repeat("\0", 1024))->view(DType::Float32, [4, 64])->to($cuda);
(new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-vulkan:0' => '2G']]))->computeInto($g, ['y' => $dst], $in);
echo "placed on ggml-vulkan, into cuda memory: ", $near($back($dst), $want), "\n";

$both = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0' => '2G', 'ggml:ggml-vulkan:0' => '2G'], 'pins' => ['silu' => 'ggml:ggml-vulkan:0', 'matmul' => 'ggml:ggml-cuda:0']]);
echo "placed over both: ", $near($back($both->compute($g, $in)[0]), $want), "\n";
$ts = array_values(array_unique(array_map(fn($s) => $s['target'], $both->placement($g, $in)['stages'])));
sort($ts);
echo "targets: ", implode(', ', $ts), "\n";
?>
--EXPECTF--
cuda -> ggml-vulkan: [1,-2,3.5,4]
ggml-vulkan -> cuda: [1,-2,3.5,4]
placed on ggml-vulkan, into cuda memory: as the reference
placed over both: as the reference
targets: ggml:ggml-cuda:0, ggml:ggml-vulkan:0
