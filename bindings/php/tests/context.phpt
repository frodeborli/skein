--TEST--
Skein\Context: immutable settings (with*() copies, validated); the resolved policy of each plan (Graph::stats()); resolution: the graph's configured settings > its context > the default > the priority's implications; one plan per resolved policy, reused; fromResolved() pins it; a product's own precision is recorded in the program
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Context, Graph, Input};
$x = new Input('x', DType::Float32, [2, 2]);
$g = (new Graph(['y' => Skein\matmul($x, $x)]))->withBackend('reference');
$in = ['x' => Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [2, 2])];
$pol = fn(Graph $g) => json_encode(array_map(fn($p) => $p['policy'], $g->stats()['plans']));

$a = new Context(priority: 'accurate');
$b = $a->withMatmulPrecision('medium');
echo json_encode($a->toArray()), ' ', json_encode($b->toArray()), "\n";
try { new Context(priority: 'quick'); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
try { $a->withDeterministic('yes'); } catch (TypeError $e) { echo get_class($e), "\n"; }

$g->compute($in);
echo 'default:  ', $pol($g), "\n";
$ga = $g->withContext($a);
$ga->compute($in);
echo 'graph:    ', $pol($ga), "\n";
$gb = $g->withContext($a);
$gb->config($b);
$gb->compute($in);
echo 'config:   ', $pol($gb), "\n";
$gb->compute($in);
$st = $gb->stats()['plans'];
echo 'reused:   ', count($st) === 1 && $st[0]['runs'] >= 2 ? 'yes' : 'no', "\n";
Context::setDefault(new Context(priority: 'balanced', deterministic: true));
$g->compute($in);
echo 'setDefault: ', $pol($g), "\n";
$ga->compute($in);
echo 'graph over the default: ', $pol($ga), "\n";
Context::setDefault(null);
$p = $ga->stats()['plans'][0]['policy'];
$pinned = Context::fromResolved($p);
echo 'fromResolved: ', json_encode($pinned->toArray()), "\n";
$gp = $g->withContext($pinned);
$gp->compute($in);
echo 'pinned run: ', $pol($gp), "\n";
echo json_encode($g->withContext($a)->compute($in)[0]->toArray()), "\n";
/* the default context's backend and options apply to a graph without a backend of its own; a graph's own wins */
$plain = new Graph(['y' => Skein\matmul($x, $x)]);
Context::setDefault(new Context(backend: 'reference'));
$plain->compute($in);
echo 'default backend: ', json_encode(array_column($plain->stats()['plans'], 'backend')), "\n";
Context::setDefault(null);
$m = $g->withMetadata(['numerics' => 'exact', 'model' => 'tiny']);
$m->compute($in);
echo 'metadata: ', json_encode($m->stats()['metadata']), "\n";
?>
--EXPECT--
{"priority":"accurate"} {"priority":"accurate","matmul_precision":"medium"}
priority is 'fastest', 'balanced' or 'accurate'
TypeError
default:  [{"priority":"fastest","matmul_precision":"medium","deterministic":false,"fused_kernels":true,"numerics":null}]
graph:    [{"priority":"accurate","matmul_precision":"highest","deterministic":true,"fused_kernels":false,"numerics":null}]
config:   [{"priority":"accurate","matmul_precision":"medium","deterministic":true,"fused_kernels":false,"numerics":null}]
reused:   yes
setDefault: [{"priority":"balanced","matmul_precision":"high","deterministic":true,"fused_kernels":true,"numerics":null}]
graph over the default: [{"priority":"accurate","matmul_precision":"highest","deterministic":true,"fused_kernels":false,"numerics":null}]
fromResolved: {"priority":"accurate","matmul_precision":"highest","deterministic":true,"fused_kernels":false}
pinned run: [{"priority":"accurate","matmul_precision":"highest","deterministic":true,"fused_kernels":false,"numerics":null}]
[[7,10],[15,22]]
default backend: ["reference"]
metadata: {"numerics":"exact","model":"tiny"}
