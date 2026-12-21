--TEST--
ggml: take() out of range is an error in a fused graph too (compiler round 3). A take() of a computed value, among element-wise operations and a softmax, was taken into a generated kernel, which clamps the index: an index out of range gave the row at the edge and no error, where the same graph unfused (and the reference backend, and the language: "positions are checked") fails. A take() stays the backend's own operation, with its check; what is around it still fuses
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project};
use Skein\{Add, Mul, Take, Tanh, Softmax};
$table = Buffer::fromString(pack('g*', ...array_map(fn($i) => $i / 24, range(1, 24))))->view(DType::Float32, [12, 2]);
$ids = new Input('ids', DType::Int64, [3]);
$t = new Input('table', DType::Float32, [12, 2]);
$g = new Graph(['y' => new Softmax(new Add(new Tanh(new Take(new Mul(new Add($t, 1.0), 0.5), $ids)), 0.25), -1)]);
$in = fn(array $v) => ['ids' => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [3]), 'table' => $table];
$ref = array_values(unpack('g*', (new Project(backend: 'reference'))->compute($g, $in([11, -1, 0]))[0]->buffer->toString()));
$bad = [];
foreach (Skein\backends()['ggml'] as $name) {
    $p = new Project(backend: 'ggml', options: ['device' => $name]);
    foreach ([[1, 15, 2], [0, -13, 1]] as $v) {
        try { $p->compute($g, $in($v)); $bad[] = "$name " . json_encode($v) . ": no error"; }
        catch (Throwable $e) { if (!preg_match('/index (15|-13) .*out of range for an axis of 12/', $e->getMessage())) $bad[] = "$name " . json_encode($v) . ': ' . $e->getMessage(); }
    }
    $got = array_values(unpack('g*', $p->compute($g, $in([11, -1, 0]))[0]->to(CpuDevice::get())->buffer->toString()));
    foreach ($got as $i => $x) if (abs($x - $ref[$i]) > 1e-5) { $bad[] = "$name in range: " . json_encode($got); break; }
}
echo $bad ? implode("\n", $bad) . "\n" : "out of range: an exception on every device; in range: the reference's values\n";
?>
--EXPECT--
out of range: an exception on every device; in range: the reference's values
