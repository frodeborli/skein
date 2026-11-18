--TEST--
pjrt: values of more than 2^40 elements are refused with an exception (round 56, tools/fuzz/misuse.php: XLA ran out of host memory compiling such broadcasts, hung on pooling them, divided by zero in rfft, and full([2^62, 4]) aborted the process in absl's StatusOr); reductions of them too, as on ggml
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\{BroadcastTo, Full, MatMul, Sum, Take};
$X = new Input('x', DType::Float32, [2, 3]);
$x = Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6))->view(DType::Float32, [2, 3]);
$big = new BroadcastTo($X, [1 << 20, 1 << 21, 2, 3]);
$cases = [
    'full([2^62, 4])' => [[new Full([1 << 62, 4], 1.0, DType::Float32)], []],
    'take() of a broadcast' => [[new Take($big, new Full([2], 0, DType::Int64), 0)], ['x' => $x]],
    'sum() of a broadcast' => [[new Sum($big)], ['x' => $x]],
    'matmul of broadcast values' => [[new MatMul(new Full([1, 1 << 20], 1.0, DType::Float32), new Full([1 << 20, 1 << 21], 1.0, DType::Float32))], []],
];
foreach ($cases as $what => [$outs, $in]) {
    try { (new Skein\Project(backend: 'pjrt'))->compute((new Graph($outs)), $in); echo "$what: no exception\n"; }
    catch (Throwable $e) { echo "$what: ", str_contains($e->getMessage(), '2^40') ? 'refused' : $e->getMessage(), "\n"; }
}
// a value of ordinary size still runs
echo json_encode((new Skein\Project(backend: 'pjrt'))->compute((new Graph([new Sum($X)])), ['x' => $x])[0]->to(Buffers\CpuDevice::get())->toArray()), "\n";
?>
--EXPECT--
full([2^62, 4]): refused
take() of a broadcast: refused
sum() of a broadcast: refused
matmul of broadcast values: refused
21
