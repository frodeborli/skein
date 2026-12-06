--TEST--
ggml: (archs round 6) a skein-node's memory budget holds a weight file once however many plans read it: a decode and a prefill program over one 1 MB weight on a node of 1.5 MB both compile and run (each plan was charged the whole weight: the second of a 25 GB model was refused on a 43 GB node)
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul};

$tmp = sys_get_temp_dir() . '/skein-node-shared-' . getmypid();
@mkdir("$tmp/models", 0777, true);
$tmp = realpath($tmp);
register_shutdown_function(function () use ($tmp) { @unlink("$tmp/models/w.bin"); @rmdir("$tmp/models"); @rmdir($tmp); });
$secret = node_secret();
[$proc, $addr, $log] = node_start($secret, ['--models', "$tmp/models", '--memory', '1536k']);
node_client($addr, $secret);
$n = 512;   /* 512 x 512 Float32: 1 MiB */
file_put_contents("$tmp/models/w.bin", str_repeat(pack('f', 0.5), $n * $n));
$w = fn() => Buffer::fromFile("$tmp/models/w.bin", 0, $n * $n * 4)->view(DType::Float32, [$n, $n]);
$p = new Project(backend: 'node', options: ['device' => 'n1/ggml-cpu:0']);
$keep = [];   /* (both programs alive: two plans on the node at once) */
foreach ([1, 4] as $rows) {   /* (a program a shape: a plan each) */
    $keep[] = $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [$rows, $n]), $w())]);
    $x = Buffer::fromString(str_repeat(pack('f', 1), $rows * $n))->view(DType::Float32, [$rows, $n]);
    try { $r = $p->compute($g, ['x' => $x])[0]->to(Buffers\CpuDevice::get())->toArray()[0][0]; }
    catch (Throwable $e) { $r = substr($e->getMessage(), 0, 60); }
    echo $rows, ' rows: ', $r, "\n";
}
$r = $p->compute($keep[0], ['x' => Buffer::fromString(str_repeat(pack('f', 1), $n))->view(DType::Float32, [1, $n])])[0]->to(Buffers\CpuDevice::get())->toArray()[0][0];
echo 'again: ', $r, "\n";
?>
--EXPECT--
1 rows: 256
4 rows: 256
again: 256
