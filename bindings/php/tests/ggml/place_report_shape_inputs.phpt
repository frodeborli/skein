--TEST--
placement (compiler round 17): a graph placed for each shape, asked for its placement with inputs of a shape it has run with, reports that run's plan: its runs and what its stage measured. The report was of the program with its sizes unknown, a plan no run uses (no runs, its temporary memory a guess; under a host limit, refused for the memory the running plan holds). Inputs of a shape not run yet are a plan of their own, as before
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
$N = 512;
$x = fn(int $rows) => Buffer::fromString(str_repeat(pack('g', 0.5), $rows * $N))->view(DType::Float32, [$rows, $N]);
$in = new Input('x', DType::Float32, ['n', $N]);
$g = new Graph(['y' => (($in * 2.0 + 1.0) * 3.0 - $in) * 0.5]);
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
for ($i = 0; $i < 3; $i++) [$y] = array_values($p->compute($g, ['x' => $x(64)]));
echo "ran: ", $y[5][7], "\n";
$show = fn(array $r) => $r['handover']['runs'] . ' runs, temporary memory ' . $r['stages'][0]['temporary_source'];
echo "no inputs: ", $show($p->placement($g)), "\n";
echo "the inputs it ran with: ", $show($p->placement($g, ['x' => $x(64)])), "\n";
echo "inputs of another shape: ", $show($p->placement($g, ['x' => $x(32)])), "\n";
?>
--EXPECT--
ran: 2.75
no inputs: 3 runs, temporary memory measured
the inputs it ran with: 3 runs, temporary memory measured
inputs of another shape: 0 runs, temporary memory guess
