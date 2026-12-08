--TEST--
ggml-cuda, round 91: a plan with the plugin's own nodes runs as one CUDA graph by itself (option run_graph, default on; ggml's own graphs off for its parts only, not process-wide as SKEIN_GGML_RUN_GRAPHS=1): round 88's checks without the variable. The inputs change between replays and the results with them (host inputs uploaded before the replay; a device input at another address captured anew); a symbolic dimension's sizes in turn, each right; captures and replays counted; a plan without own nodes, and run_graph=off, not captured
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
// an own node (the AWQ product) between ggml's nodes: three parts
$g = new Graph(['y' => new Tanh(new Add(new MatMul(new Tanh(new MatMulNbits($x, $q, $s, $z, $N, $K, 32)), $m), -0.1))]);
$host = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->convert(DType::Float32)->toArray();
$rows = function (int $r, int $seed) use ($K) { $v = []; for ($i = 0; $i < $r * $K; $i++) $v[] = sin(($i + 1) * 0.013 * $seed); return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, [$r, $K])->convert(DType::Float16); };
$ref = new Project(backend: 'reference');
$info = fn(Project $p, Graph $g) => array_map(fn($pl) => $pl['backend_info'] ?? [], $p->stats($g)['plans']);
foreach (['on' => [], 'off' => ['run_graph' => 'off']] as $mode => $o) {
    $cuda = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'] + $o);
    $bad = []; $prev = null; $changed = 0;
    foreach ([[2, 1], [2, 2], [2, 3], [2, 4], [2, 5], [3, 6], [2, 7], [3, 8], [2, 9]] as $k => [$r, $seed]) {
        $in = $rows($r, $seed);
        if ($k === 4) $in = $in->to(new Skein\ggml\Device('ggml-cuda:0'));
        $got = $host($cuda->compute($g, ['x' => $in])[0]);
        $want = $host($ref->compute($g, ['x' => $rows($r, $seed)])[0]);
        $err = 0.0;
        foreach ($want as $a => $row) foreach ($row as $b => $v) $err = max($err, abs($v - $got[$a][$b]));
        if ($err > 4e-3) $bad[] = "run $k ($r rows): off by $err";
        if ($prev !== null && $got !== $prev) $changed++;
        $prev = $got;
    }
    $i = $info($cuda, $g);
    $caps = array_sum(array_column($i, 'run_graph_captures')); $reps = array_sum(array_column($i, 'run_graph_replays'));
    echo "run_graph $mode: ", $bad ? implode('; ', $bad) : 'right at every run', "; results changed $changed of 8 times; ", $caps > 0 && $reps > 0 ? 'captured and replayed' : ($caps + $reps ? "captures $caps, replays $reps" : 'not captured'), "\n";
}
// no own node: ggml's own graphs, the run not captured whole
$g2 = new Graph(['y' => new Tanh(new MatMul(new Input('x', DType::Float16, [null, $N]), $m))]);
$p2 = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'mv16' => 'off']);   // (ternary round 7: a product of 4 rows of a small weight is the plugin's own node by default)
foreach (range(1, 4) as $k) $p2->compute($g2, ['x' => Buffer::fromString(pack('g*', ...array_fill(0, 4 * $N, $k / 8)))->view(DType::Float32, [4, $N])->convert(DType::Float16)]);
$i = $info($p2, $g2);
echo 'no own node: ', array_sum(array_column($i, 'run_graph_captures')) ? 'captured' : 'not captured', "\n";
?>
--EXPECT--
run_graph on: right at every run; results changed 8 of 8 times; captured and replayed
run_graph off: right at every run; results changed 8 of 8 times; not captured
no own node: not captured
