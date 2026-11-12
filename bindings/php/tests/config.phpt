--TEST--
Graph::config(): the graph's shared settings, changed in place (batching, max_batch, max_batch_tokens, priority, matmul_precision, deterministic, fused_kernels, per-stage limits); the resolved settings returned and taken back; a Context as a bundle; a precision change compiles its plan at the next run; derived graphs start with a copy; compute() takes no Context
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Context, Graph, Input};
$x = new Input('x', DType::Float32, [2, 2]);
$g = (new Graph(['y' => Skein\matmul($x, $x)]))->withBackend('reference');
$in = ['x' => Buffer::fromString(pack('g*', 1, 2, 3, 4))->view(DType::Float32, [2, 2])];
echo json_encode($g->config()), "\n";
echo json_encode($g->config(['max_batch' => 4, 'max_batch_tokens' => 512, 'stages' => [1 => ['max_batch' => 2], 'ggml-cuda:0' => ['max_batch_tokens' => 64]]])), "\n";
$g->config(['max_batch_tokens' => null, 'stages' => [1 => ['max_batch' => null]]]);
echo json_encode($g->config()), "\n";
foreach ([['max_batch' => -1], ['quick' => 1], ['batching' => 'sometimes'], ['stages' => [0 => ['priority' => 'fastest']]], ['require_kernels' => true], ['max_batch' => [1]]] as $bad) {
    try { $g->config($bad); echo "accepted\n"; } catch (ValueError | TypeError $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
}
echo json_encode($g->config()), "\n";   // (nothing of a refused call changed)
// the precision: the next run compiles the plan of the new settings
$g->compute($in);
$g->config(['matmul_precision' => 'highest']);
$g->compute($in);
echo json_encode(array_map(fn($p) => [$p['policy']['matmul_precision'], $p['runs']], $g->stats()['plans'])), "\n";
// a Context as a bundle of settings; one that says where to run is refused
$g->config(new Context(priority: 'accurate')->withBatching('off', 3));
echo json_encode($g->config()), "\n";
try { $g->config(new Context(backend: 'reference')); } catch (ValueError $e) { echo $e->getMessage(), "\n"; }
// a derived graph starts with a copy; each is configured on its own from then on
$h = $g->withBackend('reference');
$g->config(['max_batch' => 6]);
echo $h->config()['max_batch'], ' ', $g->config()['max_batch'], "\n";
// the resolved settings pin another graph exactly
$k = (new Graph(['y' => Skein\matmul($x, $x)]))->withBackend('reference');
echo $k->config($g->config()) === $g->config() ? 'pinned' : 'differs', "\n";
// compute() carries no settings
try { $g->compute($in, context: new Context()); } catch (Error $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
try { $g->computeInto(['y' => $in['x']], $in, new Context()); } catch (Error $e) { echo get_class($e), "\n"; }
?>
--EXPECT--
{"priority":"fastest","matmul_precision":"medium","deterministic":false,"fused_kernels":true,"numerics":null,"batching":"dynamic","max_batch":8,"max_batch_tokens":0,"stages":[]}
{"priority":"fastest","matmul_precision":"medium","deterministic":false,"fused_kernels":true,"numerics":null,"batching":"dynamic","max_batch":4,"max_batch_tokens":512,"stages":{"1":{"max_batch":2},"ggml-cuda:0":{"max_batch_tokens":64}}}
{"priority":"fastest","matmul_precision":"medium","deterministic":false,"fused_kernels":true,"numerics":null,"batching":"dynamic","max_batch":4,"max_batch_tokens":0,"stages":{"ggml-cuda:0":{"max_batch_tokens":64}}}
ValueError: max_batch is a number of rows (0: the default), not '-1'
ValueError: sk_graph_config(): no setting 'quick' (batching, max_batch, max_batch_tokens, priority, matmul_precision, deterministic, fused_kernels, numerics, stage.<stage>.<key>)
ValueError: batching is 'dynamic' or 'off', not 'sometimes'
ValueError: sk_graph_config(): a stage has max_batch, max_batch_tokens and numerics of its own, not 'priority'
ValueError: config(): require_kernels is a setting of a graph's backend (withBackend(), withContext()), not a shared one
TypeError: config(): 'max_batch' is array, not a setting's value (int, bool, string or null)
{"priority":"fastest","matmul_precision":"medium","deterministic":false,"fused_kernels":true,"numerics":null,"batching":"dynamic","max_batch":4,"max_batch_tokens":0,"stages":{"ggml-cuda:0":{"max_batch_tokens":64}}}
[["highest",1]]
{"priority":"accurate","matmul_precision":"highest","deterministic":true,"fused_kernels":false,"numerics":null,"batching":"off","max_batch":3,"max_batch_tokens":0,"stages":{"ggml-cuda:0":{"max_batch_tokens":64}}}
config(): a Context's backend, options, devices, placement and waiter say where and how a graph runs, not its shared settings (Graph::withContext())
3 6
pinned
ArgumentCountError: Skein\Graph::compute() does not accept unknown named parameters
ArgumentCountError
