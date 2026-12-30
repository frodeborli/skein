--TEST--
ggml-cuda (compiler 4): an autocast step's BFloat16 copies of its Float32 weights in one launch (as torch's foreach kernels), not a launch each;
the same values (the same conversion), a chain of products and their gradients within BFloat16's rounding of the reference's
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Cast, Graph, Input, MatMul, Mul, Permute, Project, Sum, Tanh};
mt_srand(5);
$R = 256; $D = 128; $L = 5;
$v = ['x' => (new Cast(gfd_rand([$R, $D], 1.0), DType::Float32))->compute(), 'r' => (new Cast(gfd_rand([$R, $D], 1.0), DType::Float32))->compute()];
for ($l = 0; $l < $L; $l++) $v["w$l"] = (new Cast(gfd_rand([$D, $D], 0.1), DType::Float32))->compute();
$I = []; foreach ($v as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
$h = $I['x'];
for ($l = 0; $l < $L; $l++) $h = new Tanh(new MatMul($h, new Permute($I["w$l"], [1, 0])));
$wrt = []; for ($l = 0; $l < $L; $l++) $wrt["w$l"] = $I["w$l"];
$g = new Graph(['y' => $h] + Skein\grad(new Sum(new Mul($h, $I['r'])), $wrt));
/* (6: x is an input of the run too) */
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);   /* (the default 'medium': autocast) */
$out = $p->compute($g, array_intersect_key($v, $g->inputs));
$got = array_map(fn($t) => gfd_flat($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get())), array_combine(array_keys(['y' => 1] + $wrt), $out));
$want = array_map('gfd_flat', array_combine(array_keys(['y' => 1] + $wrt), (new Project(backend: 'reference'))->compute($g, array_intersect_key($v, $g->inputs))));
preg_match('/"to_bf16":\[(\d+),(\d+)\]/', json_encode($p->stats($g)), $m);
echo $m ? "weights' copies: $m[1] in $m[2] launch" . ($m[2] === '1' ? '' : 'es') : 'no multi-tensor copies', "\n";
$off = [];
foreach ($want as $k => $wv) { $sc = max(array_map('abs', $wv)); $d = 0.0; foreach ($wv as $e => $z) $d = max($d, abs($z - $got[$k][$e])); if ($d > 3e-2 * $sc) $off[] = sprintf('%s %.3g of %.3g', $k, $d, $sc); }
echo $off ? 'off: ' . implode(', ', $off) : "the result and the gradients within BFloat16's rounding of the reference's", "\n";
?>
--EXPECT--
weights' copies: 6 in 1 launch
the result and the gradients within BFloat16's rounding of the reference's
