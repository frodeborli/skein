--TEST--
Project::compile() (compiler round 4, item 0): the plan a run of these input shapes would use is compiled and nothing is computed (the plan is listed with no runs); the run at those shapes then compiles nothing; another shape is another plan; the outputs named are the run's set (a plan per set of outputs); an unknown output is a ValueError. On the reference backend and each ggml device
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
$x = new Input('x', DType::Float32, ['n', 4]);
$g = new Graph(['y' => $x * 2.0 + 1.0, 's' => new Skein\Sum($x)]);
$in = fn(int $n) => ['x' => Buffer::fromString(pack('f*', ...range(1, 4 * $n)))->view(DType::Float32, [$n, 4])];
$targets = [['backend' => 'reference', 'options' => []]];
foreach (Skein\backends()['ggml'] ?? [] as $d) if (!str_starts_with($d, 'ggml-rpc')) $targets[] = ['backend' => 'ggml', 'options' => ['device' => $d]];
foreach ($targets as $t) {
    $p = new Project(backend: $t['backend'], options: $t['options']);
    $name = $t['backend'] . ($t['options'] ? ' ' . $t['options']['device'] : '');
    $p->compile($g, $in(3), ['y']);
    $plans = $p->stats($g)['plans'] ?? [];
    $ran = array_sum(array_map(fn($pl) => $pl['runs'] ?? 0, $plans));
    echo "$name: compiled ", count($plans), " plan(s), ", $ran, " run(s)\n";
    $y = (new Buffer(4 * 12))->view(DType::Float32, [3, 4]);
    $p->computeInto($g, ['y' => $y], $in(3));
    $after = $p->stats($g)['plans'] ?? [];
    echo "$name: after a run at those shapes ", count($after), " plan(s), ", array_sum(array_map(fn($pl) => $pl['runs'] ?? 0, $after)), " run(s); y[2][3] = ", $y->toArray()[2][3], "\n";
    $p->compile($g, $in(5), ['y']);
    echo "$name: another shape: ", count($p->stats($g)['plans'] ?? []), " plan(s)\n";
    try { $p->compile($g, $in(3), ['nope']); echo "$name: no error\n"; }
    catch (ValueError $e) { echo "$name: ", $e->getMessage(), "\n"; }
}
?>
--EXPECTREGEX--
(reference|ggml ggml-[a-z]+:\d+): compiled 1 plan\(s\), 0 run\(s\)
\1: after a run at those shapes 1 plan\(s\), 1 run\(s\); y\[2\]\[3\] = 25
\1: another shape: [12] plan\(s\)
\1: Unknown output 'nope'
(?:(?:reference|ggml ggml-[a-z]+:\d+): compiled 1 plan\(s\), 0 run\(s\)
(?:reference|ggml ggml-[a-z]+:\d+): after a run at those shapes 1 plan\(s\), 1 run\(s\); y\[2\]\[3\] = 25
(?:reference|ggml ggml-[a-z]+:\d+): another shape: [12] plan\(s\)
(?:reference|ggml ggml-[a-z]+:\d+): Unknown output 'nope'
?)*
