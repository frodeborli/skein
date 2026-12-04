--TEST--
ggml: (round 104) a lone call 300 ms after the last callers of a graph on one device ended runs at once, not through the queue: callers are expected back with their next call only within their measured turnaround (and four times its deviation and a millisecond). An intermediate version kept expecting them until a second had passed, so a lone call queued for callers that had ended (batching.phpt: 7 runs for 13 calls)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin with ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add};
use function Skein\setup_async;

$g = new Graph(['y' => new Add(new Input('x', DType::Float32, ['batch', 4]), 1.0)]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0', 'async_min_ns' => 0]);
$row = fn(int $k) => Buffer::fromString(pack('f*', $k, $k, $k, $k))->view(DType::Float32, [1, 4]);
$p->compute($g, ['x' => $row(0)]);
setup_async(fn($s) => Fiber::suspend($s));
for ($round = 0; $round < 2; $round++) {   /* (callers that come back: their turnaround measured) */
    $fibers = $streams = [];
    for ($k = 0; $k < 4; $k++) $fibers[$k] = new Fiber(fn() => $p->compute($g, ['x' => $row($k)]));
    foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
    while ($streams) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
        foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
    }
}
usleep(300000);
$before = $p->stats($g)['batching']['coalesced_runs'];
$y = $p->compute($g, ['x' => $row(7)])[0]->jsonSerialize();
$after = $p->stats($g)['batching']['coalesced_runs'];
echo "the lone call: ", $after === $before ? 'ran at once' : 'went through the queue', "\n";
var_dump($y === [[8.0, 8.0, 8.0, 8.0]]);
?>
--EXPECT--
the lone call: ran at once
bool(true)
