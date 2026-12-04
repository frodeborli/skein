--TEST--
ggml: (round 103) in a Project, turns are per device in host memory: a run on ggml-cpu (300 ms: the plugin's test hook pass_delay_us) and a run on the reference backend's CPU in another fiber compute at the same time. Before, both took their turn on the one physical device "host" (as a GPU of unified memory and the CPU do on a Mac), so the second waited for the first to end: on a Mac the two stages of a pipeline (ggml-metal, ggml-cpu) never computed at the same time
--SKIPIF--
<?php if (getenv('SKEIN_PHPT_PARALLEL')) die('skip timing: runs in the serial pass'); if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs the ggml plugin with ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, Mul};
use function Skein\setup_async;

$x = new Input('x', DType::Float32, [4]);
$slow = new Graph(['y' => new Add($x, 1.0)]);
$fast = new Graph(['y' => new Mul($x, 2.0)]);
$v = Buffer::fromString(pack('f*', 1, 2, 3, 4))->view(DType::Float32, [4]);
$p = new Project(options: ['async_min_ns' => 0]);
$p->add($slow, name: 'slow', backend: 'ggml', devices: 'ggml-cpu:0', options: ['pass_delay_us' => 'ggml-cpu:0=300000', 'async_min_ns' => 0]);
$p->add($fast, name: 'fast', backend: 'reference');
$p->compute($slow, ['x' => $v]);   /* (the first runs measure: a run goes asynchronously once measured) */
$p->compute($fast, ['x' => $v]);

setup_async(fn($s) => Fiber::suspend($s));
$t0 = hrtime(true);
$end = [];
$fibers = ['slow' => new Fiber(function () use ($p, $slow, $v, $t0, &$end) { $p->compute($slow, ['x' => $v]); $end['slow'] = (hrtime(true) - $t0) / 1e6; }),
           'fast' => new Fiber(function () use ($p, $fast, $v, $t0, &$end) { $p->compute($fast, ['x' => $v]); $end['fast'] = (hrtime(true) - $t0) / 1e6; })];
$streams = [];
foreach ($fibers as $k => $f) { $s = $f->start(); if (!$f->isTerminated()) $streams[$k] = $s; }
while ($streams) {
    $r = $streams; $w = $e = null;
    if (!stream_select($r, $w, $e, 30)) throw new Exception('timeout');
    foreach ($r as $k => $_) { $s = $fibers[$k]->resume(); if ($fibers[$k]->isTerminated()) unset($streams[$k]); else $streams[$k] = $s; }
}
echo "the slow run: ", $end['slow'] >= 250 ? 'about 300 ms' : sprintf('%.0f ms', $end['slow']), "\n";
echo "the fast run: ", $end['fast'] < 150 ? 'done while the slow one ran' : sprintf('after %.0f ms (the slow one ended at %.0f ms)', $end['fast'], $end['slow']), "\n";
?>
--EXPECT--
the slow run: about 300 ms
the fast run: done while the slow one ran
