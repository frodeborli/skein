--TEST--
ggml: (round 104) a graph on one device run by callers that come back every step (decode) runs the same compositions every time: six projects, each two rounds of 16 callers of 24 steps, give the same passes by rows in the second round (200 ms after the first, whose callers are given up by then; the first round's first passes run before the callers' turnaround is measured). Its callers expected back are waited for until a failure guard far past their due time; given up within the measured deviation (a race), the compositions changed with the timing and the Generator's tokens of a BF16 model differed from run to run (gen-gates.sh: 2 or 3 token sums in 10 runs)
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin with ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh};
use function Skein\setup_async;

$n = 32;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = Buffer::fromString(str_repeat(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 32, range(0, $n - 1))), $n))->view(DType::Float32, [$n, $n]);
$g = new Graph(['y' => new Tanh(new MatMul($x, $m))]);
$row = fn(int $k) => Buffer::fromString(pack('f*', ...array_fill(0, $n, cos($k))))->view(DType::Float32, [1, $n]);
setup_async(fn($s) => Fiber::suspend($s));
$round = function (Project $p) use ($g, $row) {
    $fibers = $streams = [];
    for ($k = 0; $k < 16; $k++) $fibers[$k] = new Fiber(function () use ($p, $g, $row, $k) { for ($s = 0; $s < 24; $s++) { $p->compute($g, ['x' => $row($k + $s)]); usleep(300); } });
    foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
    while ($streams) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
        foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
    }
};
$seen = [];
for ($i = 0; $i < 6; $i++) {
    $p = new Project(backend: 'ggml', maxBatch: 16, options: ['device' => 'ggml-cpu:0', 'pass_delay_us' => 'ggml-cpu:0=1500+100', 'async_min_ns' => 0]);
    for ($j = 0; $j < 3; $j++) $p->compute($g, ['x' => $row($j)]);   /* (measured) */
    $round($p);   /* (the first round: its first passes run before the callers' turnaround is measured, by the timing) */
    $before = $p->stats($g)['batching']['batch_rows'];
    usleep(200000);   /* (the first round's callers given up: a round started within their guard finds some of them expected, by the timing) */
    $round($p);
    $rows = [];
    foreach ($p->stats($g)['batching']['batch_rows'] as $r => $c) if ($c - ($before[$r] ?? 0) > 0) $rows[$r] = $c - ($before[$r] ?? 0);
    ksort($rows);
    $seen[json_encode($rows)] = ($seen[json_encode($rows)] ?? 0) + 1;
}
echo count($seen) === 1 ? "one composition in 6 projects\n" : json_encode($seen) . "\n";
?>
--EXPECT--
one composition in 6 projects
