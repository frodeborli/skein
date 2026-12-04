--TEST--
ggml: (round 104) a graph on one device whose callers come back every step (decode) in two groups merges them into one pass a step: the wait for the other group's rows costs less than the pass it saves. 8 + 8 callers started 3 ms apart; passes of 2 ms and 0.5 ms a row (the plugin's test hook pass_delay_us). The rule weighed one step only: it waited only where the rows here cost less than a pass's fixed cost, so the groups stayed apart, two passes a step for ever (the 35B on a 3090 decoded 32 sequences in groups of 12 and 21 rows, 25 + 33 ms a step against 47 ms for all 33, at 347 to 637 tokens a second from run to run)
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin with ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Tanh};
use function Skein\setup_async;

$n = 64;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = Buffer::fromString(str_repeat(pack('f*', ...array_map(fn($i) => sin($i * 0.37) / 64, range(0, $n - 1))), $n))->view(DType::Float32, [$n, $n]);
$g = new Graph(['y' => new Tanh(new MatMul($x, $m))]);
$p = new Project(backend: 'ggml', maxBatch: 16, options: ['device' => 'ggml-cpu:0', 'pass_delay_us' => 'ggml-cpu:0=2000+500', 'async_min_ns' => 0]);
$row = fn(int $k) => Buffer::fromString(pack('f*', ...array_fill(0, $n, cos($k))))->view(DType::Float32, [1, $n]);
for ($i = 0; $i < 3; $i++) $p->compute($g, ['x' => $row($i)]);   /* (measured) */

setup_async(fn($s) => Fiber::suspend($s));
$steps = 16;
$fibers = $wait = $sleep = [];
for ($k = 0; $k < 16; $k++) $fibers[$k] = new Fiber(function () use ($p, $g, $row, $k, $steps) {
    if ($k >= 8) Fiber::suspend(['sleep', 0.003]);   /* (the second group 3 ms later) */
    for ($s = 0; $s < $steps; $s++) { $p->compute($g, ['x' => $row($k + $s)]); usleep(700); }   /* (each caller's host work a step: a sampler's) */
});
$take = function ($k, $v) use (&$wait, &$sleep, &$fibers) {
    if ($fibers[$k]->isTerminated()) { unset($fibers[$k]); return; }
    if (is_array($v)) $sleep[$k] = microtime(true) + $v[1]; else $wait[$k] = $v;
};
foreach ($fibers as $k => $f) $take($k, $f->start());
while ($fibers) {
    $now = microtime(true);
    foreach ($sleep as $k => $t) if ($t <= $now) { unset($sleep[$k]); $take($k, $fibers[$k]->resume()); }
    if (!$fibers) break;
    $r = $wait; $w = $e = null;
    $to = $sleep ? max(0, min($sleep) - microtime(true)) : 30;
    if ($r) { if (stream_select($r, $w, $e, (int)$to, (int)(fmod($to, 1) * 1e6)) === false) throw new Exception('select'); }
    else { usleep((int)($to * 1e6)); $r = []; }
    foreach ($r as $k => $_) { unset($wait[$k]); $take($k, $fibers[$k]->resume()); }
}
$st = $p->stats($g);
$rows = $st['pipeline']['stages'][0]['batch_rows'] ?? $st['batching']['batch_rows'] ?? [];
$big = $rows[16] ?? 0;
echo "passes of all 16 rows: ", $big >= 0.6 * $steps ? 'most steps' : json_encode($rows), "\n";
?>
--EXPECT--
passes of all 16 rows: most steps
