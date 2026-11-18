--TEST--
Project settings: validated; the resolved policy of each plan (Project::stats()); resolution: the recipe's add() settings > the project's > prefer's implications; one plan per resolved policy, reused; the default project has the default settings; a project's backend applies to a recipe without one of its own; a product's own precision is recorded in the program
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\MatMul;
$x = new Input('x', DType::Float32, [2, 2]);
$g = new Graph(['y' => new MatMul($x, $x)]);
$in = ['x' => Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [2, 2])];
$pol = fn(Project $p, Graph $g) => json_encode(array_map(fn($q) => $q['policy'], $p->stats($g)['plans']));

try { new Project(prefer: 'quick'); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
try { new Project(matmulPrecision: 'extreme'); } catch (ValueError $e) { echo get_class($e), "\n"; }

$d = new Project(backend: 'reference');
$d->compute($g, $in);
echo 'default:  ', $pol($d, $g), "\n";
$a = new Project(backend: 'reference', prefer: 'accuracy');
$a->compute($g, $in);
echo 'project:  ', $pol($a, $g), "\n";
$a->add($g, matmulPrecision: 'medium');
$a->compute($g, $in);
echo 'add():    ', $pol($a, $g), "\n";
$a->compute($g, $in);
$st = $a->stats($g)['plans'];
echo 'reused:   ', count($st) === 1 && $st[0]['runs'] >= 2 ? 'yes' : 'no', "\n";
$b = new Project(backend: 'reference', prefer: 'balance', deterministic: true);
$b->compute($g, $in);
echo 'balance: ', $pol($b, $g), "\n";
$a->add($g, matmulPrecision: 'highest');
$a->compute($g, $in);
echo 'add() over the project: ', $pol($a, $g), "\n";
echo json_encode($b->compute($g, $in)[0]->toArray()), "\n";
/* the default project: every device found, the default settings, run through the recipe's compute() */
$plain = new Graph(['y' => new MatMul($x, $x)]);
$plain->compute($in);
echo 'default project: ', json_encode(array_map(fn($q) => $q['policy']['prefer'], Project::default()->stats($plain)['plans'])), "\n";
/* a project's backend applies to a graph without one of its own */
$r = new Project(backend: 'reference');
$r->compute($plain, $in);
echo 'project backend: ', json_encode(array_column($r->stats($plain)['plans'], 'backend')), "\n";
$m = $g->withMetadata(['numerics' => 'exact', 'model' => 'tiny']);
$r->compute($m, $in);
echo 'metadata: ', json_encode($r->stats($m)['metadata']), "\n";
?>
--EXPECT--
new Project(): prefer is 'speed', 'balance' or 'accuracy', not 'quick'
ValueError
default:  [{"prefer":"speed","matmul_precision":"medium","deterministic":false,"fused_kernels":true,"numerics":null}]
project:  [{"prefer":"accuracy","matmul_precision":"highest","deterministic":true,"fused_kernels":false,"numerics":null}]
add():    [{"prefer":"accuracy","matmul_precision":"medium","deterministic":true,"fused_kernels":false,"numerics":null}]
reused:   yes
balance: [{"prefer":"balance","matmul_precision":"high","deterministic":true,"fused_kernels":true,"numerics":null}]
add() over the project: [{"prefer":"accuracy","matmul_precision":"highest","deterministic":true,"fused_kernels":false,"numerics":null}]
[[7,10],[15,22]]
default project: ["speed"]
project backend: ["reference"]
metadata: {"numerics":"exact","model":"tiny"}
