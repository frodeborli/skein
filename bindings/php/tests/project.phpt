--TEST--
Skein\Project: graphs added, memory by kind, a budget that refuses a run with the holders listed (reference backend)
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip skein extension not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{DType, Tensor};
use Skein\{Graph, Input, Project};
use Skein\Mul;

$x = new Input('x', DType::Float32, [128, 128]);
$g = new Graph(['y' => new Mul($x, 2.0)]);
$g2 = new Graph(['y' => new Mul($x, 2.0)]);   // (the same structure: its own holder in the project)
$v = Tensor::fromArray(array_fill(0, 128, array_fill(0, 128, 1.0)), DType::Float32);
$p = new Project(backend: 'reference');
$p->add($g, name: 'first', rank: 'background');
$p->add($g2, name: 'second');
$p->compute($g, ['x' => $v]);
$m = $p->memory($g);
echo json_encode(array_keys($m)), ' state ', $m['reference:cpu']['state'], ' ', $m['reference:cpu']['source'], "\n";
echo json_encode(array_map(fn($h) => [$h['name'], $h['rank'], $h['runs'], $h['running']], $p->memory()['graphs'])), "\n";
$p->setBudget('cpu', '80K');   // the first holds 64 KB of state: the second's 64 KB do not fit next to it
try { $p->compute($g2, ['x' => Tensor::fromArray(array_fill(0, 128, array_fill(0, 128, 2.0)), DType::Float32)]); echo "ran\n"; }
catch (Skein\DoesNotFitException $e) {
    echo $e->getMessage(), "\n";
    echo json_encode([$e->breakdown['graph'], $e->breakdown['budget'], $e->breakdown['held'][0]['name'], $e->breakdown['held'][0]['state']]), "\n";
}
$p->compute($g, ['x' => $v]);   // the same tensors again: no more than before
echo "first ran again\n";
$p->setBudget('cpu');
$p->compute($g2, ['x' => $v]);
$j = $p->memory();
echo json_encode([$j['leases'], $j['refused'], $j['devices'][0]['target'], $j['devices'][0]['held']['state']]), "\n";
unset($g, $g2, $e);   // (the exception's trace holds the graph as an argument)
echo count($p->memory()['graphs']), " graphs after release\n";
foreach ([fn() => $p->setBudget('cpu', 'lots'), fn() => $p->setBudget('cpu', fraction: 1.5), fn() => $p->add(new Graph(['y' => new Mul($x, 1.0)]), rank: 'urgent'), fn() => $p->reside(new Graph(['y' => new Mul($x, 1.0)]), 'moon'), fn() => new Project(['cpu' => ['memory' => '1G']])] as $f) {
    try { $f(); echo "no error\n"; } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
}
$d = Project::default()->memory();
echo json_encode([$d['default'], $d['devices']]), "\n";
?>
--EXPECT--
["reference:cpu"] state 65536 plan
[["first","background",1,0]]
'second' does not fit on cpu in this project: it keeps 64 KB there (weights 0 KB, state 64 KB; working memory, 0 KB, is temporary and not counted), and the project allows 80 KB there, of which 64 KB is held by 'first' (background, idle: weights 0 KB, state 64 KB, working memory 0 KB), and none of it can be moved off: what is held is state (a sequence's KV cache, optimizer moments), weights that 'second' shares, or weights with nowhere to go (host memory full and no spill directory). To make room: give the project more of cpu (Project::setBudget()), let go of a model you no longer use (unset it so its graphs are released), give the project a spill directory, or run 'second' on another device.
["second",81920,"first",65536]
first ran again
[3,1,"cpu",65536]
0 graphs after release
ValueError: The budget must be a size such as '20G', '512M' or a number of bytes, not 'lots'
ValueError: A budget fraction is between 0 and 1 (it is 1.5 for 'cpu')
ValueError: A rank is 'background', 'normal' or 'interactive', not 'urgent'
ValueError: Skein\Project::reside(): Argument #2 ($where) must be 'device', 'host', 'drop' or 'spill', not 'moon'
ValueError: Skein\Project::__construct(): Argument #1 ($devices) has a device setting 'memory' (budget, fraction, reserve, role)
[true,[]]
