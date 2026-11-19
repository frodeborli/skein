--TEST--
ggml: round 73's misuse findings on every ggml device against the reference: take() of a UInt8 index input out of range raises the exception (its values were not checked on the host: ggml-cpu aborted, the GPUs read out of range); rope of an odd feature dimension runs as the reference's (ggml-cuda aborted, ggml-cpu differed: ggml's kernels take pairs of features)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType, Tensor};
use Skein\{Graph, Input, Project, Rope, Take};
$bad = [];
$table = Tensor::fromArray([1.0, 2.0, 3.0, 4.0, 5.0], DType::Float32);
$take = new Graph(['y' => new Take($table, new Input('i', DType::UInt8, [2]), 0)]);
$x = new Input('x', DType::Float32, [1, 2, 5, 17]);
$rope = new Graph(['y' => new Rope($x, new Input('p', DType::Int64, [5]), 10000.0, 8)]);
$xv = Tensor::fromArray(array_map(fn($k) => sin($k * 0.37), range(0, 169)), DType::Float32)->reshape([1, 2, 5, 17]);
$pv = Tensor::fromArray([0, 3, 7, 20, 99], DType::Int64);
$want = (new Project(backend: 'reference'))->compute($rope, ['x' => $xv, 'p' => $pv])[0]->toArray();
$flat = function ($a) { $o = []; array_walk_recursive($a, function ($v) use (&$o) { $o[] = $v; }); return $o; };
foreach (Skein\backends()['ggml'] as $d) {
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    try { $p->compute($take, ['i' => Tensor::fromArray([1, 254], DType::UInt8)]); $bad[] = "$d take of 254: no error"; }
    catch (Throwable $e) { if (!str_contains($e->getMessage(), 'index 254')) $bad[] = "$d take of 254: " . $e->getMessage(); }
    $got = $p->compute($take, ['i' => Tensor::fromArray([4, 0], DType::UInt8)])[0]->to(CpuDevice::get())->toArray();
    if ($got !== [5.0, 1.0]) $bad[] = "$d take in range: " . json_encode($got);
    $got = $p->compute($rope, ['x' => $xv, 'p' => $pv])[0]->to(CpuDevice::get())->toArray();
    $g = $flat($got); $w = $flat($want); $worst = 0.0;
    foreach ($g as $k => $v) $worst = max($worst, abs($v - $w[$k]));
    if ($worst > 1e-5) $bad[] = "$d rope of 17 features: differs by $worst";
}
echo $bad ? implode("\n", $bad) . "\n" : "take of a UInt8 index out of range: an exception; rope of 17 features: as the reference\n";
?>
--EXPECT--
take of a UInt8 index out of range: an exception; rope of 17 features: as the reference
