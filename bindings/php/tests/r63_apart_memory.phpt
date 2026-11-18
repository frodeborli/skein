--TEST--
Round 63: the memory of a stage kept apart counts what it hands on in its own memory as well (a training step's optimizer update kept on another device makes the new weights and moments in the backend's memory before they are copied out: counting only its largest value estimated a BFloat16 model's update on the CPU at 19.2 GB where ggml held 28.2 GB), and BFloat16 elementwise operations count their Float32 copies while they run (a backend without BFloat16 kernels computes them in Float32)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Adamw, Cast, MatMul, Sum};
use function Skein\grad;
function zeros(array $shape, DType $t = DType::Float32): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * $t->byteSize()))->view($t, $shape); }
$sim = [
    'fast' => ['kind' => 'cuda', 'memory' => '24G', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24, 'matmul_gflops' => ['f32' => 30000, 'f16' => 60000, 'i8' => 60000]],
    'old' => ['kind' => 'vulkan', 'memory' => '8G', 'backend' => 'ggml', 'bw_gbps' => 250, 'link_gbps' => 12, 'matmul_gflops' => ['f32' => 4000, 'f16' => 4000, 'i8' => 4000]],
    'host' => ['kind' => 'cpu', 'memory' => '64G', 'backend' => 'ggml', 'bw_gbps' => 4, 'matmul_gflops' => ['f32' => 500, 'f16' => 100, 'i8' => 500]],
];
echo "-- training kept apart: 8 weights of 4 MB with Adam; the update on 'old' hands on 24 new tensors (96 MB)\n";
$x = new Input('x', DType::Float32, [4096, 1024]);
$ws = [];
$h = $x;
for ($i = 0; $i < 8; $i++) { $ws["w$i"] = new Input("w$i", DType::Float32, [1024, 1024]); $h = new Cast(new MatMul($h, new Cast($ws["w$i"], DType::Float16)), DType::Float32); }
$loss = new Sum($h);
$gr = grad($loss, $ws);
$out = ['loss' => $loss];
$t = new Input('t', DType::Float32, []);
foreach ($ws as $n => $w) [$out[$n], $out["m.$n"], $out["v.$n"]] = array_values((new Adamw($w, $gr[$n], new Input("m.$n", DType::Float32, [1024, 1024]), new Input("v.$n", DType::Float32, [1024, 1024]), $t))->results);
$p = (new Skein\Project(backend: 'auto', options: ['devices' => ['fast' => '400M', 'old', 'host'], 'simulate' => $sim]))->placement(new Graph($out));
$after = end($p['stages']);
echo "kept apart: ", count($p['kept_apart']) > 0 ? 'yes' : 'no', "; the last stage on {$after['device']}\n";
printf("its activations count what it hands on: %s (%.0f MB, it hands on %.0f MB)\n", var_export($after['activations'] >= 24 * 4 * 2**20, true), $after['activations'] / 2**20, 24 * 4);

echo "-- BFloat16 elementwise: the most alive while one runs counts its operands and result in Float32 (twice their bytes): a + b of 8 MB each, 56 MB at least\n";
$e16 = fn(DType $d) => (new Skein\Project(backend: 'auto', options: ['devices' => ['fast'], 'simulate' => $sim]))->placement(new Graph(['y' => (new Input('a', $d, [2048, 2048]) + new Input('b', $d, [2048, 2048])) * 2.0]), [])['stages'][0];
[$s16, $sbf] = [$e16(DType::Float16), $e16(DType::BFloat16)];
printf("Float16 exec %.0f MB, BFloat16 exec %.0f MB: %s\n", $s16['acts_exec'] / 2**20, $sbf['acts_exec'] / 2**20, var_export($sbf['acts_exec'] >= (8 + 2 * 3 * 8) * 2**20, true));   // (the sum's result, and a, b and it in Float32)
?>
--EXPECTF--
-- training kept apart: 8 weights of 4 MB with Adam; the update on 'old' hands on 24 new tensors (96 MB)
kept apart: yes; the last stage on old
its activations count what it hands on: true (%d MB, it hands on 96 MB)
-- BFloat16 elementwise: the most alive while one runs counts its operands and result in Float32 (twice their bytes): a + b of 8 MB each, 56 MB at least
Float16 exec %d MB, BFloat16 exec %d MB: true
