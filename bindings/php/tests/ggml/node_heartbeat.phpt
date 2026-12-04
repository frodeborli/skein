--TEST--
ggml: (round 104) a skein-node that stops answering (SIGSTOP: its connection stays open) is found gone by its unanswered heartbeat: a call fails after SKEIN_NODE_TIMEOUT (2 s) with an error naming the node, not never; a call after that fails at once
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Add};

$secret = node_secret();
[$proc, $addr, $log] = node_start($secret, ['--name', 'quiet']);
node_client($addr, $secret, ['SKEIN_NODE_TIMEOUT' => 2]);
$x = Buffer::fromString(pack('f*', 1, 2, 3, 4))->view(DType::Float32, [4]);
$g = new Graph(['y' => new Add(new Input('x', DType::Float32, [4]), 1.0)]);
$p = new Project(backend: 'node', options: ['device' => 'quiet/ggml-cpu:0']);
$p->compute($g, ['x' => $x]);
echo "first: ok\n";
node_signal($proc, 'STOP');
foreach (['stopped', 'after'] as $k) {
    $t = microtime(true);
    try { $p->compute($g, ['x' => $x]); $m = 'no error'; } catch (Throwable $e) { $m = $e->getMessage(); }
    $t = microtime(true) - $t;
    $ok = $k === 'stopped' ? $t > 0.2 && $t < 6 : $t < 0.5;
    echo "$k: ", $ok ? 'in time' : sprintf('%.2f s', $t), ": ", str_replace($addr, 'ADDR', $m), "\n";
}
node_signal($proc, 'CONT');
?>
--EXPECT--
first: ok
stopped: in time: the node quiet (ADDR) is gone: no reply to the heartbeat for 2 s
after: in time: the node quiet (ADDR) is gone: no reply to the heartbeat for 2 s
