--TEST--
ggml: (archs round 6) a skein-node never aborts on a client's program: a shape ggml refuses (a GGML_ASSERT in a reshape while the program is translated) answers the client with an error naming the step and ggml's message, and the node stays up and serves the next program (the node aborted, killing every client's connection, on the 30B's 512-token prefill)
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};

putenv('SKEIN_GGML_TEST_REFUSE=1');   /* (the node gets it; this process too: the node plugin does not translate here) */
$secret = node_secret();
[$proc, $addr, $log] = node_start($secret);
node_client($addr, $secret);
$p = new Project(backend: 'node', options: ['device' => 'n1/ggml-cpu:0']);
$bad = new Graph(['y' => new Input('x', DType::Float32, ['__refuse__', 4]) * 2]);
$x = Buffer::fromString(pack('f*', 1, 2, 3, 4))->view(DType::Float32, [1, 4]);
try { $p->compute($bad, ['x' => $x]); echo "no error\n"; }
catch (Throwable $e) { echo str_contains($e->getMessage(), 'ggml refused') ? "the client got ggml's refusal\n" : 'another error: ' . substr($e->getMessage(), 0, 200) . "\n"; }
echo 'the node is up: ', proc_get_status($proc)['running'] ? 'yes' : 'no', "\n";
$good = new Graph(['y' => new Input('x', DType::Float32, [1, 4]) * 2]);
echo json_encode($p->compute($good, ['x' => $x])[0]->to(Buffers\CpuDevice::get())->toArray()), "\n";
?>
--EXPECT--
the client got ggml's refusal
the node is up: yes
[[2,4,6,8]]
