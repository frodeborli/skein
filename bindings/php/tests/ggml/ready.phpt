--TEST--
ggml (round 96): Skein\ready() of a tensor written by deferred runs: outside a fiber it returns when they are done; in a fiber with a waiter the fiber waits on a stream that becomes readable then, while the others run; a host tensor or a tensor with nothing pending returns at once; and the process ends after it (its waiting thread hung the exit once)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, MatMul, Tanh, Add};
$H = 256;
$w = []; for ($i = 0; $i < $H * $H; $i++) $w[] = cos($i * 0.11) * 0.06;
$W = Buffer::fromString(pack('g*', ...$w))->view(DType::Float32, [$H, $H]);
$x = new Input('x', DType::Float32, [1, $H]);
$g = new Graph(['y' => new Tanh(new Add(new MatMul($x, $W), 0.1))]);
$ok = [];
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $dev = new Skein\ggml\Device($d);
    $start = Buffer::fromString(str_repeat(pack('g', 0.5), $H))->view(DType::Float32, [1, $H]);
    $want = $start;
    for ($s = 0; $s < 20; $s++) $want = $p->compute($g, ['x' => $want])[0]->to(CpuDevice::get());
    $want = $want->buffer->toString();
    $run = function () use ($p, $g, $dev, $start, $H) {   // 20 queued runs, each reading the last one's result on the device
        $t = [$start->to($dev), Buffer::fromString(str_repeat("\0", 4 * $H))->view(DType::Float32, [1, $H])->to($dev)];
        $was = Skein\defer_runs(true);
        for ($s = 0; $s < 20; $s++) $p->computeInto($g, ['y' => $t[($s + 1) % 2]], ['x' => $t[$s % 2]]);
        Skein\defer_runs($was);
        Skein\ready($t[0]);
        return $t[0]->to(CpuDevice::get())->buffer->toString();
    };
    $bad = [];
    if ($run() !== $want) $bad[] = 'outside a fiber: the result differs';
    Skein\ready($start);   // (host memory: nothing to wait for)
    Skein\setup_async(fn($s) => Fiber::suspend($s));
    $f = new Fiber($run);
    $s = $f->start(); $waits = 0;
    while (!$f->isTerminated()) { $waits++; $r = [$s]; $w = $e = null; stream_select($r, $w, $e, 30); $s = $f->resume(); }
    Skein\setup_async(null);
    if ($f->getReturn() !== $want) $bad[] = 'in a fiber: the result differs';
    if (str_starts_with($d, 'ggml-cuda') && $waits < 1) $bad[] = 'in a fiber: the fiber did not wait';
    $ok[] = $bad ? "$d: " . implode('; ', $bad) : null;
}
echo implode("\n", array_filter($ok)) ?: 'every device: the results; the fiber waited', "\n";
?>
--EXPECT--
every device: the results; the fiber waited
