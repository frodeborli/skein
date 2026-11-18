--TEST--
ggml: take() of indices out of range, given as an input in host memory, fails with an exception naming the index and the axis on every ggml device (round 54: ggml's get_rows read out of range, or aborted the process); indices computed in the graph out of range: an exception after the run (round 56; ggml-cpu aborted)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Add, Take};
$table = Buffer::fromString(pack('g*', ...range(1, 24)))->view(DType::Float32, [12, 2]);
$ids = new Input('ids', DType::Int64, [3]);
$t = new Input('table', DType::Float32, [12, 2]);
$bad = [];
foreach ([new Take($t, $ids), new Take($table, $ids)] as $k => $y) {   /* the table an input, and a tensor of the graph */
    $g = new Graph(['y' => $y]);
    foreach (Skein\backends()['ggml'] as $name) {
        $run = fn(array $v) => (new Project(backend: 'ggml', options: ['device' => $name]))->compute($g, ['ids' => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [3])] + ($k ? [] : ['table' => $table]))[0];
        foreach ([[1, 15, 2], [0, -13, 1]] as $v) {
            try { $run($v); $bad[] = "$name " . json_encode($v) . ": no error"; }
            catch (Throwable $e) { if (!preg_match('/index (15|-13) .*out of range for an axis of 12/', $e->getMessage())) $bad[] = "$name " . json_encode($v) . ': ' . $e->getMessage(); }
        }
        $got = array_values(unpack('g*', $run([11, -1, 0])->to(Buffers\CpuDevice::get())->buffer->toString()));
        if ($got !== [23.0, 24.0, 23.0, 24.0, 1.0, 2.0]) $bad[] = "$name in range: " . json_encode($got);
    }
}
echo $bad ? implode("\n", $bad) . "\n" : "out of range: an exception on every device; in range: the rows\n";
// indices computed in the graph (round 56: ggml-cpu aborted the process on them, the GPUs read out of range): clamped for the kernel and
// counted, an exception after the run on every device
foreach (Skein\backends()['ggml'] as $name) {
    try {
        (new Project(backend: 'ggml', options: ['device' => $name]))->compute((new Graph(['y' => new Take($table, new Add($ids, 100))])), ['ids' => Buffer::fromString(pack('q*', 1, 2, 3))->view(DType::Int64, [3])]);
        echo "$name computed: no error\n";
    } catch (Throwable $e) { if (!preg_match('/computed in the graph is out of range for an axis of 12 \(3 of them\); this run\'s results are not valid/', $e->getMessage())) echo "$name computed: ", $e->getMessage(), "\n"; }
}
echo "computed: an exception after the run on every device\n";
?>
--EXPECT--
out of range: an exception on every device; in range: the rows
computed: an exception after the run on every device
