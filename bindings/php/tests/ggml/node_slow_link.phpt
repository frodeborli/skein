--TEST--
ggml: (round 104) over a slow link (each of the skein-node's replies held back 200 ms: --link-delay-us) the runs of a stage on the node are pipelined: four calls in fibers are all sent before the first answer comes, so they end together after about one delay, not one after another (800 ms); the results are those of this machine's CPU
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, Tanh};
use function Skein\setup_async;

$secret = node_secret();
[$proc, $addr, $log] = node_start($secret, ['--link-delay-us', '200000']);
node_client($addr, $secret);
$g = new Graph(['y' => new Tanh(new Add(new Input('x', DType::Float32, [4]), 1.0))]);
$p = new Project(options: ['async_min_ns' => 0]);
$p->add($g, name: 'remote', backend: 'node', devices: 'n1/ggml-cpu:0', options: ['async_min_ns' => 0]);
$here = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
$xs = array_map(fn($i) => Buffer::fromString(pack('f*', $i, $i + 1, $i + 2, $i + 3))->view(DType::Float32, [4]), range(0, 3));
$p->compute($g, ['x' => $xs[0]]);   /* (compiled, measured) */
$p->compute($g, ['x' => $xs[0]]);

setup_async(fn($s) => Fiber::suspend($s));
$t0 = hrtime(true);
$end = $got = [];
$fibers = $streams = [];
foreach ($xs as $i => $x) $fibers[$i] = new Fiber(function () use ($p, $g, $x, $i, $t0, &$end, &$got) { $got[$i] = $p->compute($g, ['x' => $x])[0]; $end[$i] = (hrtime(true) - $t0) / 1e6; });
foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
    foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
}

$last = max($end);
echo "four calls: ", $last < 550 ? 'about one delay' : sprintf('%.0f ms (%s)', $last, json_encode(array_map('round', $end))), "\n";
$same = true;
foreach ($xs as $i => $x) $same = $same && $here->compute($g, ['x' => $x])[0]->jsonSerialize() === $got[$i]->to(Buffers\CpuDevice::get())->jsonSerialize();
var_dump($same);
?>
--EXPECT--
four calls: about one delay
bool(true)
