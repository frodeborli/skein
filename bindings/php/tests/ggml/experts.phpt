--TEST--
ggml: the products of a mixture's chosen experts (matmul of x with the transposed dequantised rows that take() picks from a block-quantised [experts, out, in] tensor) equal the reference backend, for one activation and for one per expert
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized, Take};
mt_srand(9);
$E = 6; $N = 64; $K = 128; $k = 3;
$bytes = '';
for ($b = 0; $b < $E * $N * $K / 32; $b++) { $bytes .= pack('v', 0x2400 + mt_rand(0, 0x3ff)); for ($i = 0; $i < 32; $i++) $bytes .= chr(mt_rand(0, 255)); }   // Q8_0 blocks, small positive scales
$W = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q8_0', [$E, $N, $K]);
$ids = new Input('ids', DType::Int64, [$k]);   // (computed in a model: the router's top-k)
$x1 = new Input('x', DType::Float32, [1, 1, $K]);
$xk = new Input('x', DType::Float32, [$k, 1, $K]);
$sel = new Permute(new Cast(new Take($W, $ids, 0), DType::Float32), [0, 2, 1]);
foreach (['one activation' => [$x1, [1, 1, $K]], 'one per expert' => [$xk, [$k, 1, $K]]] as $label => [$x, $shape]) {
    $g = new Graph(['y' => new MatMul($x, $sel)]);
    $in = ['x' => nop_rand($shape), 'ids' => Buffer::fromString(pack('q*', 4, 0, 4))->view(DType::Int64, [$k])];
    $want = nop_flat((new Project(backend: 'reference'))->compute($g, $in)[0]);
    foreach (Skein\backends()['ggml'] as $name) {
        $got = nop_flat((new Project(backend: 'ggml', options: ['device' => $name]))->compute($g, $in)[0]);
        $d = 0; $m = 0; foreach ($want as $i => $v) { $d = max($d, abs($v - $got[$i])); $m = max($m, abs($v)); }
        echo "$name $label: ", $d <= 1e-5 * $m ? 'as the reference' : "differs by $d of $m", "\n";
    }
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+ one activation: as the reference\n)+(ggml-[a-z]+:\d+ one per expert: as the reference\n?)+
