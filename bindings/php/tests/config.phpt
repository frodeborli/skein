--TEST--
Project::add() overrides and Project::settings(): a recipe's own settings over the project's (batching, max_batch, max_batch_tokens, prefer, matmul_precision, deterministic, fused_kernels, per-stage limits), with their sources; refused values change nothing; a precision change compiles its plan at the next run; a Project's settings as a bundle; a second add() changes what a shared recipe gives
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
$p = new Project(backend: 'reference');
$vals = fn(Project $p, Graph $g) => json_encode(array_map(fn($v) => $v['value'], array_diff_key($p->settings($g), ['devices' => 1])));
echo $vals($p, $g), "\n";
$p->add($g, maxBatch: 4, maxBatchTokens: 512, stages: [1 => ['max_batch' => 2], 'ggml-cuda:0' => ['max_batch_tokens' => 64]]);
echo $vals($p, $g), "\n";
echo json_encode(array_map(fn($v) => $v['source'], array_intersect_key($p->settings($g), ['max_batch' => 1, 'prefer' => 1, 'stage.1.max_batch' => 1]))), "\n";
$p->add($g, maxBatchTokens: 0);
echo $vals($p, $g), "\n";
foreach ([['maxBatch' => -1], ['batching' => 'sometimes'], ['stages' => [0 => ['prefer' => 'speed']]], ['prefer' => 'fastest'], ['stages' => [0 => ['quick' => 1]]]] as $bad) {
    try { $p->add($g, ...$bad); echo "accepted\n"; } catch (ValueError | TypeError $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
}
echo $vals($p, $g), "\n";   // (nothing of a refused call changed)
// the precision: the next run compiles the plan of the new settings
$p->compute($g, $in);
$p->add($g, matmulPrecision: 'highest');
$p->compute($g, $in);
echo json_encode(array_map(fn($q) => [$q['policy']['matmul_precision'], $q['runs']], $p->stats($g)['plans'])), "\n";
// a Project as a bundle of settings: what prefer implies, and where each setting came from
$b = new Project(backend: 'reference', prefer: 'accuracy', batching: 'off', maxBatch: 3);
echo json_encode(array_map(fn($v) => [$v['value'], $v['source']], array_intersect_key($b->settings($g), ['prefer' => 1, 'matmul_precision' => 1, 'deterministic' => 1, 'fused_kernels' => 1, 'batching' => 1, 'max_batch' => 1]))), "\n";
try { new Project(prefer: 'quick'); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
// a shared recipe: a second add() changes what it gives, in the project it was added to only
$h = new Graph(['y' => new MatMul($x, $x)]);
$p->add($h, maxBatch: 3);
$p->add($h, maxBatch: 6);
echo $p->settings($h)['max_batch']['value'], ' ', $b->settings($h)['max_batch']['value'], "\n";
// compute() carries no settings
try { $p->compute($g, $in, 1); } catch (Error $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
?>
--EXPECT--
{"backend":"reference","batching":"dynamic","deterministic":false,"fused_kernels":true,"matmul_precision":"medium","max_batch":"auto","max_batch_tokens":0,"prefer":"speed"}
{"backend":"reference","batching":"dynamic","deterministic":false,"fused_kernels":true,"matmul_precision":"medium","max_batch":4,"max_batch_tokens":512,"prefer":"speed","stage.1.max_batch":2,"stage.ggml-cuda:0.max_batch_tokens":64}
{"max_batch":"add()","prefer":"what prefer implies","stage.1.max_batch":"add()"}
{"backend":"reference","batching":"dynamic","deterministic":false,"fused_kernels":true,"matmul_precision":"medium","max_batch":4,"max_batch_tokens":0,"prefer":"speed","stage.1.max_batch":2,"stage.ggml-cuda:0.max_batch_tokens":64}
ValueError: add(): max_batch is a whole number of rows, 0 or more (0 or 'auto': measured per stage), not '-1'
ValueError: add(): batching is 'dynamic' or 'off', not 'sometimes'
ValueError: add(): 'stage.0.prefer' is not stage.<index or device>.<max_batch | max_batch_tokens | numerics>
ValueError: add(): prefer is 'speed', 'balance' or 'accuracy', not 'fastest'
ValueError: add(): 'stage.0.quick' is not stage.<index or device>.<max_batch | max_batch_tokens | numerics>
{"backend":"reference","batching":"dynamic","deterministic":false,"fused_kernels":true,"matmul_precision":"medium","max_batch":4,"max_batch_tokens":0,"prefer":"speed","stage.1.max_batch":2,"stage.ggml-cuda:0.max_batch_tokens":64}
[["highest",1]]
{"batching":["off","new Project()"],"deterministic":[true,"what prefer implies"],"fused_kernels":[false,"what prefer implies"],"matmul_precision":["highest","what prefer implies"],"max_batch":[3,"new Project()"],"prefer":["accuracy","new Project()"]}
new Project(): prefer is 'speed', 'balance' or 'accuracy', not 'quick'
6 3
TypeError: An output name must be of type string, int given
