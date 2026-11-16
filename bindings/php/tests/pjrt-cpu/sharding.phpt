--TEST--
pjrt (XLA's CPU plugin, 4 host devices): shard() and the option mesh partition a graph (SPMD, Shardy): split inputs, data-parallel gradients, column- and row-split products, a 2x2 mesh, constraints inside the graph; the same values as one device
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('pjrt-cpu:3', Skein\backends()['pjrt'] ?? [])) die('skip no PJRT CPU plugin with 4 devices (SKEIN_PJRT_PLUGIN, SKEIN_PJRT_CPU_DEVICES=4)'); ?>
--FILE--
<?php
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\{shard, matmul, sum, exp, grad};
mt_srand(5);
$r = fn(array $s) => Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand(-1000, 1000) / 1000, range(1, array_product($s)))))->view(DType::Float32, $s);
$flat = function ($t) { $o = []; $a = [$t->to(Buffers\CpuDevice::get())->toArray()]; array_walk_recursive($a, function ($x) use (&$o) { $o[] = $x; }); return $o; };
$X = $r([8, 4]); $W = $r([4, 8]);
$x = new Input('x', DType::Float32, [8, 4]); $w = new Input('w', DType::Float32, [4, 8]);
$wg = $r([4, 16]); $wu = $r([4, 16]); $wd = $r([16, 4]);   /* (captured tensors: arguments of the module like inputs) */
$cases = [
    'data parallel: x split by rows, w whole; the loss and dL/dw whole' => fn() => [sum(matmul(shard($x, [0, null]), $w) ** 2), grad(sum(matmul(shard($x, [0, null]), $w) ** 2), [$w])[0]],
    'column split: w by columns, the result by columns' => fn() => [shard(matmul($x, shard($w, [null, 0])), [null, 0])],
    'row split: x by columns, w by rows (partial sums all-reduced), the result whole' => fn() => [matmul(shard($x, [null, 0]), shard($w, [0, null]))],
    'a SwiGLU MLP layer, Megatron style: gate and up split by columns, down by rows; the result whole' => fn() => [matmul(Skein\silu(matmul($x, shard($wg, [null, 0]))) * matmul($x, shard($wu, [null, 0])), shard($wd, [0, null]))],
    'a 2x2 mesh: x split both ways, a constraint inside, the result split' => fn() => [shard(exp(shard($x * 2.0, [1, 0])) + 1.0, [0, 1]), sum(shard($x, [0, 1]))],
];
foreach ($cases as $name => $f) {
    $outs = $f();
    $g = new Graph($outs);
    $mesh = str_contains($name, '2x2') ? '2x2' : '4';
    $ins = array_intersect_key(['x' => $X, 'w' => $W], $g->inputs);
    $want = (new Skein\Project(backend: 'reference'))->compute($g, $ins);
    $gp = new Skein\Project(backend: 'pjrt', options: ['device' => 'pjrt-cpu:0', 'mesh' => $mesh]);
    $got = $gp->compute($g, $ins);
    $err = 0.0;
    foreach ($want as $k => $t) foreach (array_map(null, $flat($t), $flat($got[$k])) as [$a, $b]) $err = max($err, abs($a - $b) / (1 + abs($a)));
    $info = $gp->stats($g)['plans'][0]['backend_info'] ?? [];
    printf("%s: %s (%d partitions)\n", $name, $err < 1e-5 ? 'the same' : "off by $err", $info['partitions'] ?? 1);
}
$in = Buffer::fromString(pack('g*', ...range(1, 8)))->view(DType::Float32, [8]);
$dst = (new Buffer(32))->view(DType::Float32, [8]);
(new Skein\Project(backend: 'pjrt', options: ['device' => 'pjrt-cpu:0', 'mesh' => '4']))->computeInto(new Graph(['y' => shard(new Input('v', DType::Float32, [8]), [0]) * 2.0]), ['y' => $dst], ['v' => $in]);
echo 'computeInto: ', json_encode($dst->toArray()), "\n";
foreach ([['4', fn() => shard(new Input('v', DType::Float32, [6]), [0])], ['8', fn() => shard(new Input('v', DType::Float32, [8]), [0])], ['2x', fn() => shard(new Input('v', DType::Float32, [8]), [0])],
    ['4', fn() => shard(new Input('v', DType::Float32, [8]), [1])]] as [$mesh, $f])
    try { (new Skein\Project(backend: 'pjrt', options: ['device' => 'pjrt-cpu:0', 'mesh' => $mesh]))->compute((new Graph(['y' => $f() + 1.0])), ['v' => (new Buffer(64))->view(DType::Float32, [$f()->shape->toArray()[0]])]); echo "no error\n"; }
    catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
try { shard($x, [0]); } catch (Throwable $e) { echo get_class($e), ': ', $e->getMessage(), "\n"; }
?>
--EXPECTF--
data parallel: x split by rows, w whole; the loss and dL/dw whole: the same (4 partitions)
column split: w by columns, the result by columns: the same (4 partitions)
row split: x by columns, w by rows (partial sums all-reduced), the result whole: the same (4 partitions)
a SwiGLU MLP layer, Megatron style: gate and up split by columns, down by rows; the result whole: the same (4 partitions)
a 2x2 mesh: x split both ways, a constraint inside, the result split: the same (4 partitions)
computeInto: [2,4,6,8,10,12,14,16]
%s: pjrt: shard(): dimension 0 (6) does not split evenly over 4 devices
%s: pjrt: a mesh of 8 devices, the plugin has 4 (XLA's CPU plugin: SKEIN_PJRT_CPU_DEVICES)
%s: pjrt: the mesh is its axes' sizes, '4' or '2x2', not '2x'
%s: pjrt: shard() along mesh axis 1 of a mesh of 1 axes
%s: shard(): 1 axes for a tensor of rank 2 (one per dimension: a mesh axis, or -1)
