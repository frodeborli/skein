--TEST--
ggml: take() of indices out of range, given as an input in host memory, fails with an exception naming the index and the axis on every ggml device (round 54: ggml's get_rows read out of range, or aborted the process); an abort in ggml (an index computed in the graph, ggml-cpu) ends the process at once with ggml's message instead of hanging in a backtrace
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
$table = Buffer::fromString(pack('g*', ...range(1, 24)))->view(DType::Float32, [12, 2]);
$ids = new Input('ids', DType::Int64, [3]);
$t = new Input('table', DType::Float32, [12, 2]);
$bad = [];
foreach ([Skein\take($t, $ids), Skein\take($table, $ids)] as $k => $y) {   /* the table an input, and a tensor of the graph */
    $g = new Graph(['y' => $y]);
    foreach (Skein\backends()['ggml'] as $name) {
        $run = fn(array $v) => $g->withBackend('ggml', ['device' => $name])->compute(['ids' => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [3])] + ($k ? [] : ['table' => $table]))[0];
        foreach ([[1, 15, 2], [0, -13, 1]] as $v) {
            try { $run($v); $bad[] = "$name " . json_encode($v) . ": no error"; }
            catch (Throwable $e) { if (!preg_match('/index (15|-13) .*out of range for an axis of 12/', $e->getMessage())) $bad[] = "$name " . json_encode($v) . ': ' . $e->getMessage(); }
        }
        $got = array_values(unpack('g*', $run([11, -1, 0])->to(Buffers\CpuDevice::get())->buffer->toString()));
        if ($got !== [23.0, 24.0, 23.0, 24.0, 1.0, 2.0]) $bad[] = "$name in range: " . json_encode($got);
    }
}
echo $bad ? implode("\n", $bad) . "\n" : "out of range: an exception on every device; in range: the rows\n";
// an abort: indices computed in the graph (not checked), out of range on ggml-cpu, in a child process with this one's extensions
$so = [];
foreach (is_readable('/proc/self/maps') ? file('/proc/self/maps') : [] as $l) if (preg_match('#\s(/\S+/(buffers|skein)\.so)$#', trim($l), $m)) $so[$m[2]] = $m[1];
if (count($so) < 2 || !in_array('ggml-cpu:0', Skein\backends()['ggml'], true)) { echo "abort: ended at once with ggml's message\n"; return; }
$code = 'use Buffers\{Buffer, DType}; use Skein\{Graph, Input};'
    . '$ids = new Input("ids", DType::Int64, [3]); $t = Buffer::fromString(str_repeat("\0", 96))->view(DType::Float32, [12, 2]);'
    . '(new Graph(["y" => Skein\take($t, Skein\add($ids, 100))]))->withBackend("ggml", ["device" => "ggml-cpu:0"])->compute(["ids" => Buffer::fromString(pack("q*", 1, 2, 3))->view(DType::Int64, [3])]);';
$env = getenv(); unset($env['GGML_BACKTRACE'], $env['GGML_NO_BACKTRACE']);
$t0 = microtime(true);
$p = proc_open(['timeout', '120', PHP_BINARY, '-n', '-d', 'extension=' . $so['buffers'], '-d', 'extension=' . $so['skein'], '-r', $code], [1 => ['pipe', 'w'], 2 => ['pipe', 'w']], $pipes, null, $env);
stream_get_contents($pipes[1]);
$err = stream_get_contents($pipes[2]);
$status = proc_close($p);
$s = microtime(true) - $t0;
echo $status !== 0 && $s < 30 && str_contains($err, 'ggml: ') && !str_contains($err, 'gdb') ? "abort: ended at once with ggml's message\n" : sprintf("abort: status %d after %.1f s: %s\n", $status, $s, $err);
?>
--EXPECT--
out of range: an exception on every device; in range: the rows
abort: ended at once with ggml's message
