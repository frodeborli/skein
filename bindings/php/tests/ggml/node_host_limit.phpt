--TEST--
placement (archs round 8): a skein-node's ggml-cpu is another machine's memory: the host-memory rule of a host target (widen rounds 10 and 11: the
cgroup's limit, what the process still has) applies to this process's CPU targets only. gpt-oss-120b over the 3090 and a node's ggml-cpu printed
"node:home/ggml-cpu:0 needs 39.79 GB of host memory; the process may still take 42.61 GB": a node's stages were checked against the client's memory
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
$secret = node_secret();
[$proc, $addr] = node_start($secret);
node_client($addr, $secret, ['SKEIN_TEST_HOST_LEFT' => 8 * 1024 * 1024]);   // (8 MB left in this process; the node's own memory is not this)
$nd = node_device('cpu');
var_dump($nd !== null);
$N = 2048;
$x = Buffer::fromString(str_repeat(pack('g', 0.5), $N * $N))->view(DType::Float32, [$N, $N]);   // 16 MB
$in = new Input('x', DType::Float32, [$N, $N]);
$g = fn() => new Graph(['y' => (($in * 2.0 + 1.0) * 3.0 - $in) * 0.5]);
try {
    [$y] = array_values((new Project(backend: 'auto', options: ['devices' => ["node:$nd"]]))->compute($g(), ['x' => $x]));
    echo "the node's CPU: ran, ", $y[5][7], "\n";
} catch (Skein\DoesNotFitException $e) { echo "the node's CPU: refused: ", $e->getMessage(), "\n"; }
try {
    (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->compute($g(), ['x' => $x]);
    echo "this CPU: ran\n";
} catch (Skein\DoesNotFitException $e) { echo "this CPU: refused\n"; }
?>
--EXPECT--
bool(true)
the node's CPU: ran, 2.75
this CPU: refused
