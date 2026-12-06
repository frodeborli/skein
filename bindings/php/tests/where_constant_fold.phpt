--TEST--
where() of a condition that is one value of a captured host tensor is the branch it picks (widen round 9): a layer's 'training' hole filled
with true by Graph::withInputs() (as the Trainer fills it) leaves no where, no running-statistics branch and no masked gradients in the step.
Before, both branches were computed and selected, and grad() gave each a gradient: a ResNet's 53 batch norms, forward and backward
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Graph, Input, Project, Sum, Where};
$x = new Input('x', DType::Float32, [2, 3]);
$t = new Input('training', DType::Bool, [], default: false);
$y = new Where($t, $x * 2.0, $x * 3.0 + 1.0);
$v = ['x' => Tensor::fromArray([[1, 2, 3], [4, 5, 6]], DType::Float32)];
$p = new Project(backend: 'reference');
foreach ([true, false] as $on) {
    $g = (new Graph(['y' => $y] + Skein\grad(new Sum($y * $y), ['dx' => $x])))->withInputs(['training' => $on]);
    [$yy, $dx] = $p->compute($g, $v);
    $ops = $p->stats($g)['plans'][0]['operations'] ?? -1;
    $wh = str_contains(json_encode($p->placement($g, $v) ?? []), '"where"');
    printf("%s: y %s, dx %s, %s\n", $on ? 'training' : 'eval', json_encode($yy->toArray()), json_encode($dx->toArray()), $wh ? 'a where left' : 'no where');
}
$keep = (new Graph(['y' => $y]))->compute(['x' => $v['x'], 'training' => true]);   // (a hole given at run time: the where stays and selects)
echo json_encode($keep[0]->toArray()), "\n";
?>
--EXPECT--
training: y [[2,4,6],[8,10,12]], dx [[8,16,24],[32,40,48]], no where
eval: y [[4,7,10],[13,16,19]], dx [[24,42,60],[78,96,114]], no where
[[2,4,6],[8,10,12]]
