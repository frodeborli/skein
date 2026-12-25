--TEST--
ggml: (round 104) a caller that says it leaves (Project::leave(): its sequence ended) is not waited for: 16 decode callers on one device, one ends after its 4th step and the others after their 10th, each saying so: no step is longer than the others by more than 2 ms. Unsaid, the batcher waits for that caller until its failure guard (10 ms or more) before the others' pass: every sequence that ended stalled the rest of the batch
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
/* the step times of a caller that stays (ms), with the first caller leaving after its 4th step, saying so or not */
$run = function (bool $say) use ($g, $row) {
    $p = new Project(backend: 'ggml', maxBatch: 16, options: ['device' => 'ggml-cpu:0', 'pass_delay_us' => 'ggml-cpu:0=1500+100', 'async_min_ns' => 0]);
    for ($j = 0; $j < 3; $j++) $p->compute($g, ['x' => $row($j)]);   /* (measured) */
    $round = function (bool $timed) use ($p, $g, $row, $say, &$t) {
    $t = [];
    $fibers = $streams = [];
    for ($k = 0; $k < 16; $k++) $fibers[$k] = new Fiber(function () use ($p, $g, $row, $k, $say, $timed, &$t) {
        for ($s = 0; $s < 10; $s++) {
            $p->compute($g, ['x' => $row($k + $s)]);
            if ($k === 5 && $timed) $t[] = hrtime(true) / 1e6;
            usleep(200);
            if ($k === 0 && $s === 3) break;
        }
        if ($say) $p->leave($g);   /* (each caller, when it ends: the first after its 4th step, the others after their 10th) */
    });
    foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
    while ($streams) {
        $r = $streams; $w = $e = null;
        if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
        foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
    }
    };
    $round(false);   /* (the compositions' plans compiled: a compile in the timed round is a longer step) */
    usleep(200000);
    $round(true);
    $d = [];
    for ($i = 1; $i < count($t); $i++) $d[] = $t[$i] - $t[$i - 1];
    return $d;
};
$extraOf = function (bool $say) use ($run) {   /* the longest step over the median step (ms) */
    $d = array_slice($run($say), 1);   /* (the steps after the first: the first caller's first call runs alone, a step ahead of the others) */
    $sorted = $d;
    sort($sorted);
    return max($d) - $sorted[intdiv(count($sorted), 2)];
};
foreach ([true, false] as $say) {
    $extra = $extraOf($say);
    /* (compiler round 20) one stall of the machine is a longer step too (a gate under load: "a step 36.1 ms longer", once; 10 of 10 alone): a caller
     * that is waited for costs its 10 ms or more in every run, a stall does not come back, so the said case is run again, twice at most */
    for ($again = 0; $say && $extra >= 2 && $again < 2; $again++) $extra = min($extra, $extraOf(true));
    echo $say ? 'said: ' : 'unsaid: ', $say ? ($extra < 2 ? 'no step longer than the others' : sprintf('a step %.1f ms longer', $extra)) : ($extra > 5 ? 'a step waited for the caller that left' : sprintf('only %.1f ms longer', $extra)), "\n";
}
?>
--EXPECT--
said: no step longer than the others
unsaid: a step waited for the caller that left
