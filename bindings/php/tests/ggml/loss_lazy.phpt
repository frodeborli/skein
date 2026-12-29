--TEST--
ggml-cuda: Trainer::step() returns a lazy Loss: the step returns once its work is queued (it does not wait for the device), ->value waits for it and equals the loss of the same step on the reference backend, a device error of a deferred step (an index out of range) is raised at ->value, and in a fiber with a waiter ->value suspends only that fiber
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0');
if (!is_file(__DIR__ . '/../../skein-std/vendor/autoload.php') && !getenv('SKEIN_STD')) die('skip needs skein-std'); ?>
--INI--
memory_limit=4G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';
use Buffers\{Buffer, DType};
use Skein\{CrossEntropy, Graph, Input, Mul, Sum, Take};
use Skein\nn\Linear;
use Skein\train\{AdamW, Loss, Trainer};

$data = function (int $rows, int $w) {
    return ['x' => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.01), range(1, $rows * $w))))->view(DType::Float32, [$rows, $w]),
            'y' => Buffer::fromString(pack('q*', ...array_map(fn($i) => $i % $w, range(1, $rows))))->view(DType::Int64, [$rows])];
};
$net = function (int $rows, int $w) { Skein\seed(3); $h = new Linear($w, $w, new Input('x', DType::Float32, [$rows, $w]), name: 'a'); return new Linear($w, $w, new Skein\Relu($h), name: 'b'); };
$make = fn(int $rows, int $w, array $o) => new Trainer(...['model' => $net($rows, $w), 'loss' => fn($out, $b) => new CrossEntropy($out, $b['y']), 'optimizer' => new AdamW(lr: 1e-4)] + $o);

// the value of the first step is the reference backend's
$small = $data(32, 64);
$t = $make(32, 64, ['devices' => ['ggml:ggml-cuda:0']]);
$r = $make(32, 64, ['backend' => 'reference']);
$l = $t->step($small);
echo "a Loss: ", $l instanceof Loss ? 'yes' : 'no', "\n";
$want = $r->step($small)->value;
echo "->value is the reference loss: ", abs($l->value - $want) <= 1e-3 * max(1.0, abs($want)) ? 'yes' : "NO {$l->value} $want", "\n";
echo "ready after ->value, and echo gives it: ", $l->isReady() && (string)$l === (string)$l->value ? 'yes' : 'no', "\n";

// step() does not wait: the call returns before the device is done (the steps after the first cross residency's promotion)
$batch = $data(1024, 2048);
$t = $make(1024, 2048, ['devices' => ['ggml:ggml-cuda:0']]);
for ($i = 0; $i < 8; $i++) $t->step($batch)->value;
$pending = 0;
for ($rep = 0; $rep < 3; $rep++) {
    $ls = [];
    for ($i = 0; $i < 8; $i++) { $l = $t->step($batch); $pending += $l->isReady() ? 0 : 1; $ls[] = $l; }
    $ls[7]->value;
}
echo "the steps return before the device is done: ", $pending >= 6 ? 'yes' : "NO (only $pending of 24 steps not ready at the return)", "\n";

// a device error of a deferred step (an index computed in the graph, out of range) is raised at ->value, naming the run (Skein\ready() waits, the error of that run is its project's)
$dev = new Skein\ggml\Device('ggml-cuda:0');
$table = Buffer::fromString(pack('g*', ...range(1, 24)))->view(DType::Float32, [12, 2])->to($dev);
$ids = new Input('ids', DType::Int64, [3]);
$g = new Graph(['loss' => new Sum(new Take(new Input('table', DType::Float32, [12, 2]), new Mul($ids, $ids)))]);
$p = new Skein\Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
$idv = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [3])->to($dev);
[$good, $bad] = [$idv([1, 2, 3]), $idv([4, 1, 1])];
$ld = Buffer::fromString("\0\0\0\0")->view(DType::Float32, [])->to($dev);
for ($i = 0; $i < 3; $i++) $p->computeInto($g, ['loss' => $ld], ['table' => $table, 'ids' => $good]);
$was = Skein\defer_runs(true);
$p->computeInto($g, ['loss' => $ld], ['table' => $table, 'ids' => $bad]);
Skein\defer_runs($was);
$loss = new Loss($ld);
try { $loss->value; $msg = 'no error'; } catch (Throwable $ex) { $msg = $ex->getMessage(); }
echo "the error surfaces at ->value, naming the run: ", preg_match('/out of range.*run \d+ of this plan/', $msg) ? 'yes' : "NO: $msg", "\n";

// in a fiber with a waiter, ->value suspends only that fiber
Skein\setup_async(function ($stream) { Fiber::suspend($stream); });
for ($i = 0; $i < 3; $i++) $t->step($batch)->value;
$t->step($batch);   // (its loss is not read: the next step is queued)
$pending = $t->step($batch);   // (not in a fiber: queued)
$ticks = 0; $got = null;
$a = new Fiber(function () use ($pending, &$got) { $got = $pending->value; });
$b = new Fiber(function () use (&$got, &$ticks) { while ($got === null) { $ticks++; Fiber::suspend(); } });
$a->start(); $b->start();
while (!$a->isTerminated() || !$b->isTerminated()) {
    if (!$a->isTerminated()) $a->resume();
    if (!$b->isTerminated()) $b->resume();
}
Skein\reset_async();
echo "the loss was read: ", is_float($got) ? 'yes' : 'no', "\n";
echo "another fiber ran while it waited: ", $ticks > 0 ? 'yes' : 'no', "\n";
?>
--EXPECT--
a Loss: yes
->value is the reference loss: yes
ready after ->value, and echo gives it: yes
the steps return before the device is done: yes
the error surfaces at ->value, naming the run: yes
the loss was read: yes
another fiber ran while it waited: yes
