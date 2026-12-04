--TEST--
ggml: (round 104) a skein-node killed while a call is in flight (a compile: its replies are held back 2 s, --link-delay-us) fails that call at once with an error naming the node, and every later call too, at once; nothing hangs
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add, Tanh};

$secret = node_secret();
[$proc, $addr, $log] = node_start($secret, ['--link-delay-us', '2000000', '--name', 'slow']);
node_client($addr, $secret);
$x = Buffer::fromString(pack('f*', 1, 2, 3, 4))->view(DType::Float32, [4]);
$g = new Graph(['y' => new Tanh(new Add(new Input('x', DType::Float32, [4]), 1.0))]);
$p = new Project(backend: 'node', options: ['device' => 'slow/ggml-cpu:0']);
$pid = proc_get_status($proc)['pid'];
$killer = proc_open(['sh', '-c', "sleep 0.7; kill -9 $pid"], [], $pipes);
foreach (['in flight', 'after'] as $k) {
    $t = microtime(true);
    try { $p->compute($g, ['x' => $x]); $m = 'no error'; } catch (Throwable $e) { $m = $e->getMessage(); }
    $t = microtime(true) - $t;
    echo "$k: ", $t < ($k === 'after' ? 0.5 : 1.9) ? 'in time' : sprintf('%.2f s', $t), ": ", str_replace($addr, 'ADDR', $m), "\n";
}
proc_close($killer);
?>
--EXPECT--
in flight: in time: the node slow (ADDR) is gone: the connection was closed
after: in time: the node slow (ADDR) is gone: the connection was closed
