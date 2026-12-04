--TEST--
ggml: (round 104) a lone call 300 ms after the last callers of a graph on one device ended runs at once, not through the queue: callers are expected back with their next call only within their measured turnaround (and four times its deviation and a millisecond). Two bugs of this round's versions queued it: entries kept for a second, and a call past the window measured as a caller coming back (its 300 ms gap made the deviation, the window became 310 ms); a call past the window now forgets the expected callers and their turnaround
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
/* (fibers: a call in a fiber may queue; one outside runs as it is) */
$in_fibers = function (array $fns): array {
    $fibers = $streams = $got = [];
    foreach ($fns as $k => $fn) $fibers[$k] = new Fiber($fn);
    foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; else $got[$k] = $f->getReturn(); }
    while ($streams) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
        foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) { unset($streams[$k]); $got[$k] = $fibers[$k]->getReturn(); } else $streams[$k] = $s; }
    }
    return $got;
};
for ($round = 0; $round < 2; $round++) $in_fibers(array_map(fn($k) => fn() => $p->compute($g, ['x' => $row($k)]), range(0, 3)));   /* (callers that come back: their turnaround measured) */
usleep(300000);
$before = $p->stats($g)['batching']['coalesced_runs'];
$y = $in_fibers([fn() => $p->compute($g, ['x' => $row(7)])[0]->jsonSerialize()])[0];
$after = $p->stats($g)['batching']['coalesced_runs'];
echo "the lone call: ", $after === $before ? 'ran at once' : 'went through the queue', "\n";
var_dump($y === [[8.0, 8.0, 8.0, 8.0]]);
?>
--EXPECT--
the lone call: ran at once
bool(true)
