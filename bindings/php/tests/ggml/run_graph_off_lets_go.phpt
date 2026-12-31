--TEST--
ggml-cuda (compiler 4): a plan whose run graphs go off for good after their instantiations failed lets go of the graphs it made before. Before: the slots kept them (their keys cleared, so never launched again) and run_graph_held_bytes still counted them against the device's budget of graphs, so that other plans' graphs were let go for them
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
$g = new Graph(['y' => new Tanh(new Add(new MatMul(new Tanh(new MatMulNbits(new Input('x', DType::Float16, [null, $K]), $q, $s, $z, $N, $K, 32)), $m), -0.1))]);   // (an own node: the run captured whole)
$host = fn($t) => $t->convert(DType::Float32)->toArray();
$in = fn(int $rows) => Buffer::fromString(pack('g*', ...array_map(fn($i) => sin(($i + 1) * 0.013), range(0, $rows * $K - 1))))->view(DType::Float32, [$rows, $K])->convert(DType::Float16);
$dev = new Skein\ggml\Device('ggml-cuda:0');
$xa = $in(2)->to($dev); $xb = $in(2)->to($dev);   // (inputs on the device, bound as they are: each buffer another key of the run)
$run = function (array $o) use ($g, $xa, $xb, $host) {
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0', 'mv16' => 'off'] + $o);
    $out = [];
    foreach ([$xa, $xa, $xa, $xb, $xb, $xb, $xb, $xb, $xb, $xb, $xb] as $x) $out[] = $host($p->compute($g, ['x' => $x])[0]);   // (the first buffer's graph made at its second run; the second's again and again)
    return [$out, $p->stats($g)['plans'][0]['backend_info']];
};
[$want] = $run([]);
[$got, $i] = $run(['graph_test' => -2]);   // (from the second instantiation on, each fails as out of memory)
printf("%s; graphs made %d, failed %d; held after they went off: %s\n", $got === $want ? 'the same results' : 'OTHER RESULTS', $i['run_graph_captures'], $i['run_graph_fails'],
    $i['run_graph_held_bytes'] === 0 ? 'nothing' : $i['run_graph_held_bytes'] . ' bytes');
?>
--EXPECT--
the same results; graphs made 1, failed 3; held after they went off: nothing
