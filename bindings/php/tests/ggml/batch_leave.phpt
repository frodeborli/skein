--TEST--
ggml: (round 104) a caller that says it leaves (Project::leave(): its sequence ended) is not waited for: 16 decode callers on one device, one ends after its 4th step and the others after their 10th, each saying so: no caller is expected back afterwards (the batching stats' callers_expected is 0). Unsaid, the callers that left stay expected: the batcher waits for each until its failure guard (10 ms or more) before the others' pass, every sequence that ended stalled the rest of the batch (counted, not timed: a step's length depends on the machine)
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
/* the callers still expected back after the round: each caller's last call is waited for to be followed by another, unless it said it leaves */
$run = function (bool $say) use ($g, $row) {
    $p = new Project(backend: 'ggml', maxBatch: 16, options: ['device' => 'ggml-cpu:0', 'pass_delay_us' => 'ggml-cpu:0=1500+100', 'async_min_ns' => 0]);
    for ($j = 0; $j < 3; $j++) $p->compute($g, ['x' => $row($j)]);   /* (measured) */
    $fibers = $streams = [];
    for ($k = 0; $k < 16; $k++) $fibers[$k] = new Fiber(function () use ($p, $g, $row, $k, $say) {
        for ($s = 0; $s < 10; $s++) {
            $p->compute($g, ['x' => $row($k + $s)]);
            if ($k === 0 && $s === 3) break;   /* (the first caller ends after its 4th step, the others after their 10th) */
        }
        if ($say) $p->leave($g);   /* (each caller, when it ends) */
    });
    foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
    while ($streams) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
        foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
    }
    return $p->stats($g)['batching']['callers_expected'];
};
/* Counted, not timed: a caller whose results were taken is expected to call again (the gather rule waits for it, a step longer, until it is given up);
 * one that says it leaves is not expected. After all 16 ended, those that said so leave none expected back, those that did not leave their last calls */
$said = $run(true);
$unsaid = $run(false);
echo "said: ", $said === 0 ? 'no caller is waited for' : "$said callers are waited for", "\n";
echo "unsaid: ", $unsaid >= 1 ? 'the callers that left are waited for' : 'no caller is waited for', "\n";
?>
--EXPECT--
said: no caller is waited for
unsaid: the callers that left are waited for
