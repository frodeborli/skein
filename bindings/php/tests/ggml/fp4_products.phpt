--TEST--
ggml: MXFP4 and NVFP4 weights (quantized(), as load() converts gpt-oss / compressed-tensors MXFP4 checkpoints) are ggml's MXFP4 and NVFP4: a product with one on ggml's CPU device equals the reference backend's dequantise-then-multiply within 1e-6 (one and five rows)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs the ggml plugin with its CPU device'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Cast, MatMul, Permute, Quantized};

$K = 256; $N = 32;
foreach (['mxfp4' => [32, 17], 'nvfp4' => [64, 36]] as $f => [$bs, $bb]) {
    mt_srand(9);
    $bytes = '';
    for ($b = 0; $b < $N * $K / $bs; $b++) {
        $blk = '';
        for ($i = 0; $i < $bb; $i++) $blk .= chr(mt_rand(0, 255));
        if ($f === 'mxfp4') $blk[0] = chr(mt_rand(118, 130));   // an E8M0 scale near 1
        else for ($s = 0; $s < 4; $s++) $blk[$s] = chr(mt_rand(0x20, 0x40));   // four finite UE4M3 scales
        $bytes .= $blk;
    }
    $w = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), $f, [$N, $K]);
    foreach ([1, 5] as $T) {
        $x = nop_rand([$T, $K], 2);
        $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [$T, $K]), new Permute(new Cast($w, DType::Float32), [1, 0]))]);
        $want = nop_flat((new Project(backend: 'reference'))->compute($g, ['x' => $x])[0]);
        $got = nop_flat((new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->compute($g, ['x' => $x])[0]);
        $m = max(array_map('abs', $want));
        $d = 0; foreach ($want as $i => $v) $d = max($d, abs($v - $got[$i]));
        echo "$f T=$T: ", $d <= 1e-6 * $m ? 'within 1e-6' : "differs by $d of $m", "\n";
    }
}
?>
--EXPECT--
mxfp4 T=1: within 1e-6
mxfp4 T=5: within 1e-6
nvfp4 T=1: within 1e-6
nvfp4 T=5: within 1e-6
