--TEST--
Project::prepare(): a computeInto() made once and run again (Skein\Call): inputs written in place, inputs replaced, states updated in place, errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip buffers_graph extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/helpers.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Add, Mul, Sum, UpdateSlice};

$p = Project::default();
// a step of a decode, in miniature: a state written in place at a position, a result from it
$x = new Input('x', DType::Float32, [2]);
$c = new Input('c', DType::Float32, [6]);
$pos = new Input('pos', DType::Int64, []);
$g = new Graph(['out.c' => new UpdateSlice($c, $x, [$pos]), 'y' => new Mul(new Sum($c), 2)]);
$xv = T(DType::Float32, [2], [1, 2]);
$cv = T(DType::Float32, [6], [0, 0, 0, 0, 0, 0]);
$pv = T(DType::Int64, [], [0]);
$y = T(DType::Float32, []);
$call = $p->prepare($g, ['out.c' => $cv, 'y' => $y], ['x' => $xv, 'c' => $cv, 'pos' => $pv]);
echo get_class($call), "\n";
for ($i = 0; $i < 3; $i++) {   // the inputs written in place between runs: each run reads them as they are
    $pv->value = 2 * $i;
    $xv[0] = $i + 1; $xv[1] = 10 * ($i + 1);
    $call->run();
    echo S($cv), ' ', S($y), "\n";
}
// the same as computeInto() from the same state
$cw = T(DType::Float32, [6], [0, 0, 0, 0, 0, 0]);
$yw = T(DType::Float32, []);
foreach ([0, 1, 2] as $i) { $pv->value = 2 * $i; $xv[0] = $i + 1; $xv[1] = 10 * ($i + 1); $p->computeInto($g, ['out.c' => $cw, 'y' => $yw], ['x' => $xv, 'c' => $cw, 'pos' => $pv]); }
echo S($cw) === S($cv) ? "same as computeInto\n" : "differs: " . S($cw) . "\n";
// run($inputs): another tensor in the place of an input, then the prepared ones again after it is replaced back
$call->run(['x' => T(DType::Float32, [2], [7, 7]), 'pos' => T(DType::Int64, [], [4])]);
echo S($cv), ' ', S($y), "\n";
$pv->value = 0;
$call->run(['x' => $xv, 'pos' => $pv]);
echo S($cv), "\n";
// a host copy PHP read of a destination is read again after a run (the run wrote it)
$before = $y->value;
$xv[0] = 100; $xv[1] = 0;
$call->run();
echo $before, " -> ", $y->value, "\n";
// an Input with a default value, not given: its default, as computeInto() takes it
$d = new Input('d', DType::Float32, [], T(DType::Float32, [], [5]));
$gd = new Graph(['z' => new Add($x, $d)]);
$z = T(DType::Float32, [2]);
$p->prepare($gd, ['z' => $z], ['x' => $xv])->run();
echo S($z), "\n";
// errors
echo E(fn() => $call->run(['nope' => $xv])), "\n";
echo E(fn() => $call->run(['x' => 3])), "\n";
echo E(fn() => $call->run(['x' => T(DType::Float32, [3], [1, 2, 3])])), "\n";
$call->run(['x' => $xv]);   // (usable after an error)
echo E(fn() => $p->prepare($g, ['nope' => $y], ['x' => $xv, 'c' => $cv, 'pos' => $pv])), "\n";
echo E(fn() => $p->prepare($g, ['y' => 3], ['x' => $xv, 'c' => $cv, 'pos' => $pv])), "\n";
echo E(fn() => $p->prepare($g, [], ['x' => $xv])), "\n";
echo E(fn() => $p->prepare($g, ['y' => T(DType::Float64, [])], ['x' => $xv, 'c' => $cv, 'pos' => $pv])->run()), "\n";
echo E(fn() => new Skein\Call()), "\n";
--EXPECT--
Skein\Call
Float32[1.0,10.0,0.0,0.0,0.0,0.0] Float320.0
Float32[1.0,10.0,2.0,20.0,0.0,0.0] Float3222.0
Float32[1.0,10.0,2.0,20.0,3.0,30.0] Float3266.0
same as computeInto
Float32[1.0,10.0,2.0,20.0,7.0,7.0] Float32132.0
Float32[3.0,30.0,2.0,20.0,7.0,7.0]
94 -> 138
Float32[105.0,5.0]
ValueError: Skein\Call::run(): Argument #1 ($inputs) names an input the call was not prepared with ('nope'): prepare() it with that input
TypeError: Input 'x' must be a Buffers\Tensor, int given
ValueError: Input 'x' must have shape [2], got [3]
ValueError: Unknown output 'nope'
TypeError: prepare(): a Graph's outputs map output names to Buffers\Tensor objects, int given
ValueError: Skein\Project::prepare(): Argument #2 ($into) names at least one output (output name => Buffers\Tensor)
ValueError: output 'y' is Float32, but the tensor to write it to is Float64
Error: A Skein\Call is made by Skein\Project::prepare()
