--TEST--
ggml-cuda, issue #6: a CUDA graph the device has not the memory to make never ends the process. ggml-cuda aborts when cudaGraphInstantiate runs out of memory (a server with 32 slots of Qwen3.8-27B AWQ on a 3090 died so after warm-up). Now: a run graph whose instantiation fails as out of memory (the test hook graph_test=-1) is computed directly, with no CUDA graph (not handed to ggml's own graphs, which would fail the same way and abort), tried again at most three times; where the device has not the memory for one (graph_test=<bytes>: the free memory a graph decision sees), neither the run's graph nor ggml's own is made, for a plan with own nodes or without. Results as without the hooks. The run graphs a device holds stay within a budget inside the memory the placement keeps for the backend's own use (graph_budget, here one graph): the least recently run plan's are let go and made again when it runs
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, MatMulNbits, Tanh, Add};

$N = 64; $K = 128; $nb = $K / 32;
mt_srand(5);
$qb = ''; for ($i = 0; $i < $N * $K / 2; $i++) $qb .= chr(mt_rand(0, 255));
$zb = ''; for ($i = 0; $i < $N * $nb / 2; $i++) $zb .= chr(mt_rand(0, 255));
$sv = []; for ($i = 0; $i < $N * $nb; $i++) $sv[] = mt_rand(100, 999) / 99991.0;
$q = Buffer::fromString($qb)->view(DType::UInt4, [$N, $K]);
$z = Buffer::fromString($zb)->view(DType::UInt4, [$N, $nb]);
$s = Buffer::fromString(pack('g*', ...$sv))->view(DType::Float32, [$N, $nb])->convert(DType::Float16);
$m = Buffer::fromString(pack('g*', ...array_map(fn($i) => sin($i * 0.37) / 8, range(0, $N * $N - 1))))->view(DType::Float32, [$N, $N])->convert(DType::Float16);
$x = new Input('x', DType::Float16, [null, $K]);
$own = new Graph(['y' => new Tanh(new Add(new MatMul(new Tanh(new MatMulNbits($x, $q, $s, $z, $N, $K, 32)), $m), -0.1))]);   // (an own node, the AWQ product: the run captured whole)
$plain = new Graph(['y' => new Tanh(new MatMul(new Input('x', DType::Float16, [null, $N]), $m))]);   // (ggml's nodes only: ggml's own graphs)
$host = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->convert(DType::Float32)->buffer->toString();
$in = fn(int $k, int $w) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin(($i + 1) * 0.013 * $k), range(0, 2 * $w - 1))))->view(DType::Float32, [2, $w])->convert(DType::Float16);
$run = function (Graph $g, int $w, array $o) use ($host, $in) {
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'mv16' => 'off'] + $o);
    $out = [];
    foreach (range(1, 8) as $k) $out[] = $host($p->compute($g, ['x' => $in($k, $w)])[0]);
    $pl = $p->stats($g)['plans'][0];
    return [$out, $pl['backend_info'] ?? []];
};
foreach (['own nodes' => [$own, $K], 'no own node' => [$plain, $N]] as $what => [$g, $w]) {
    [$want, $i0] = $run($g, $w, []);
    printf("%s, as it is: graphs made %d, failed %d, runs without one for want of memory %d; graph memory held %s\n", $what, $i0['run_graph_captures'], $i0['run_graph_fails'], $i0['run_graph_skips'],
        $i0['run_graph_held_bytes'] === ($i0['run_graph_captures'] ? $i0['run_graph_exec_bytes'] : 0) && $i0['run_graph_exec_bytes'] > 0 ? 'as counted' : json_encode($i0));
    foreach (['instantiation fails (graph_test=-1)' => ['graph_test' => -1], 'no memory for a graph (graph_test=1)' => ['graph_test' => 1]] as $how => $o) {
        [$got, $i] = $run($g, $w, $o);
        printf("  %s: %s; graphs made %d, failed %d, runs without one for want of memory %s; ggml's own graphs %s\n", $how, $got === $want ? 'the same results' : 'OTHER RESULTS', $i['run_graph_captures'], $i['run_graph_fails'], $i['run_graph_skips'] > 0 ? 'some' : 'none', $i['run_ggml_graphs_off'] ? 'off' : 'on');
    }
}
// the graphs a device holds stay within its budget (graph_budget, a test's size: one graph of each plan): two plans run in turn, each one's graph
// let go for the other's and made again, the results those of each alone
$own2 = new Graph(['y' => new Tanh(new Add(new MatMul(new Tanh(new MatMulNbits($x, $q, $s, $z, $N, $K, 32)), $m), 0.2))]);
[$want1] = $run($own, $K, []); [$want2, $i2] = $run($own2, $K, []);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'mv16' => 'off', 'graph_budget' => (int)($i2['run_graph_exec_bytes'] * 1.5)]);
$got1 = $got2 = [];
foreach (range(1, 8) as $k) { foreach (range(1, 3) as $_) $r1 = $host($p->compute($own, ['x' => $in($k, $K)])[0]); $got1[] = $r1; foreach (range(1, 3) as $_) $r2 = $host($p->compute($own2, ['x' => $in($k, $K)])[0]); $got2[] = $r2; }
$a = $p->stats($own)['plans'][0]['backend_info']; $b = $p->stats($own2)['plans'][0]['backend_info'];
printf("a budget of one graph, two plans in turn: %s; graphs made %s, let go %s; held at the end: %d of 2 plans\n", $got1 === $want1 && $got2 === $want2 ? 'the results of each alone' : 'OTHER RESULTS',
    $a['run_graph_captures'] > 1 && $b['run_graph_captures'] > 1 ? 'again and again' : "{$a['run_graph_captures']} and {$b['run_graph_captures']}", $a['run_graph_lets'] > 0 && $b['run_graph_lets'] > 0 ? 'by each' : "{$a['run_graph_lets']} and {$b['run_graph_lets']}",
    ($a['run_graph_held_bytes'] > 0) + ($b['run_graph_held_bytes'] > 0));
?>
--EXPECT--
own nodes, as it is: graphs made 1, failed 0, runs without one for want of memory 0; graph memory held as counted
  instantiation fails (graph_test=-1): the same results; graphs made 0, failed 3, runs without one for want of memory none; ggml's own graphs off
  no memory for a graph (graph_test=1): the same results; graphs made 0, failed 0, runs without one for want of memory some; ggml's own graphs off
no own node, as it is: graphs made 0, failed 0, runs without one for want of memory 0; graph memory held as counted
  instantiation fails (graph_test=-1): the same results; graphs made 0, failed 0, runs without one for want of memory none; ggml's own graphs on
  no memory for a graph (graph_test=1): the same results; graphs made 0, failed 0, runs without one for want of memory some; ggml's own graphs off
a budget of one graph, two plans in turn: the results of each alone; graphs made again and again, let go by each; held at the end: 1 of 2 plans
