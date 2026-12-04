--TEST--
ggml: (round 103) a pipeline's piece whose run fails (the test hook pass_delay_us=-1: every run of the second stage fails): the call fails with that run's error and the process goes on, for a call of 16 rows (pieces of 8, run at once), the same into a destination, and for 16 calls of fibers; a pipeline without the hook then computes. It crashed: a failed run left its destinations as its results, and the call freed a piece's row views of the destination twice (job_free, then pipe_fail's piece_done)
--SKIPIF--
<?php if (!extension_loaded('skein') || count(Skein\backends()['ggml'] ?? []) < 2) die('skip needs the ggml plugin with two devices'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, MatMul, Sigmoid, Tanh};
use function Skein\setup_async;

function F(array $v, array $shape): Buffers\Tensor { return Buffer::fromString(pack('f*', ...$v))->view(DType::Float32, $shape); }

$devs = Skein\backends()['ggml'];
$cpu = in_array('ggml-cpu:0', $devs) ? 'ggml-cpu:0' : end($devs);
$d0 = array_values(array_filter($devs, fn($d) => $d !== $cpu))[0]; $d1 = $cpu;
$n = 64;
$x = new Input('x', DType::Float32, ['batch', $n]);
$m = F(array_map(fn($i) => sin($i * 0.37) / 8, range(0, $n * $n - 1)), [$n, $n]);
$a = $x;
for ($i = 0; $i < 3; $i++) $a = new Tanh(new Add(new MatMul($a, $m), 0.01));
for ($i = 0; $i < 3; $i++) $a = new Sigmoid(new Add(new MatMul($a, $m), 0.02));
$g = new Graph(['y' => $a]);
$project = fn(array $more) => new Project(backend: 'auto', options: ['devices' => ["ggml:$d0", "ggml:$d1"], 'placement' => 'pipeline', 'pins' => ['tanh' => "ggml:$d0", 'sigmoid' => "ggml:$d1"], 'max_batch' => 8] + $more);
$bad = $project(['stage_options' => ['ggml' => ['pass_delay_us' => "$d1=-1"]]]);
$rows = fn(int $r, int $k) => F(array_map(fn($i) => cos($i * 0.1 + $k), range(0, $r * $n - 1)), [$r, $n]);

try { $bad->compute($g, ['x' => $rows(16, 0)]); echo "16 rows: no error\n"; }
catch (Throwable $e) { echo '16 rows: ', str_contains($e->getMessage(), 'the test hook pass_delay_us=-1') ? 'the run\'s error' : get_class($e) . ': ' . $e->getMessage(), "\n"; }

$dst = Buffer::fromString(str_repeat("\0", 16 * $n * 4))->view(DType::Float32, [16, $n]);   // (into a destination: each piece writes its rows of it)
try { $bad->computeInto($g, ['y' => $dst], ['x' => $rows(16, 0)]); echo "16 rows into: no error\n"; }
catch (Throwable $e) { echo '16 rows into: ', str_contains($e->getMessage(), 'the test hook pass_delay_us=-1') ? 'the run\'s error' : get_class($e) . ': ' . $e->getMessage(), "\n"; }

setup_async(fn($s) => Fiber::suspend($s));
$fibers = $streams = $errs = [];
for ($k = 0; $k < 16; $k++) $fibers[$k] = new Fiber(function () use ($bad, $g, $rows, $k, &$errs) {
    try { $bad->compute($g, ['x' => $rows(1, 50 + $k)]); } catch (Throwable $e) { $errs[$k] = str_contains($e->getMessage(), 'the test hook pass_delay_us=-1'); }
});
foreach ($fibers as $k => $f) $streams[$k] = $f->start();
while ($fibers) {
    $r = array_filter($streams); $w = $e = null;
    foreach ($fibers as $k => $f) if ($f->isTerminated()) unset($fibers[$k], $streams[$k]);
    if (!$fibers) break;
    $r = $streams;
    if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
    foreach ($r as $k => $_) {
        $s = $fibers[$k]->resume();
        if ($fibers[$k]->isTerminated()) unset($fibers[$k], $streams[$k]); else $streams[$k] = $s;
    }
}
echo '16 calls: ', count($errs) === 16 && !in_array(false, $errs, true) ? 'each the run\'s error' : json_encode($errs), "\n";
$good = $project([]);
$y = $good->compute($g, ['x' => $rows(16, 0)])[0]->to(\Buffers\CpuDevice::get())->jsonSerialize();
echo 'then: ', count($y) === 16 ? 'computes' : 'not', "\n";
?>
--EXPECT--
16 rows: the run's error
16 rows into: the run's error
16 calls: each the run's error
then: computes
