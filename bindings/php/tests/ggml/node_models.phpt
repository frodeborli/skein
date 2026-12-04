--TEST--
ggml: (round 104) a skein-node serves weight files from its --models directories only (their real paths): a weight file outside them, and a symlink inside them that leads outside, are refused with an error naming the rule; a file inside is used. A client that knows the secret could otherwise read any file the node's user can, by computing on it. The node does not start without --models
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul};

$tmp = sys_get_temp_dir() . '/skein-node-models-' . getmypid();
foreach (['models', 'outside', 'client', 'target'] as $d) @mkdir("$tmp/$d", 0777, true);
$tmp = realpath($tmp);   /* (macOS: /tmp is /private/tmp, the real path the node names) */
register_shutdown_function(function () use ($tmp) { foreach (['models/in.bin', 'models/link.bin', 'outside/out.bin', 'client/s.bin', 'target/t.bin'] as $f) @unlink("$tmp/$f"); foreach (['models', 'outside', 'client', 'target'] as $d) @rmdir("$tmp/$d"); @rmdir($tmp); });
$n = 64;
$bytes = pack('f*', ...array_map(fn($i) => sin($i) / 8, range(0, $n * $n - 1)));
file_put_contents("$tmp/models/in.bin", $bytes);
file_put_contents("$tmp/outside/out.bin", $bytes . 'xxxx');   /* (other sizes: not the file inside) */
/* the client's file outside, and in the node's directory a symlink to an equal file outside: found by its size and hash, and refused */
file_put_contents("$tmp/client/s.bin", $bytes . 'yyyyyyyy');
file_put_contents("$tmp/target/t.bin", $bytes . 'yyyyyyyy');
symlink("$tmp/target/t.bin", "$tmp/models/link.bin");

$b = node_bins();
exec(escapeshellarg($b['node']) . ' --secret ' . escapeshellarg(node_secret()) . ' 2>&1', $o, $rc);
echo "without --models: exit $rc: ", $o[0] ?? '', "\n";

$secret = node_secret();
[$proc, $addr, $log] = node_start($secret, ['--models', "$tmp/models"]);
node_client($addr, $secret);
$p = new Project(backend: 'node', options: ['device' => 'n1/ggml-cpu:0']);
$x = Buffer::fromString(str_repeat(pack('f', 1.0), $n))->view(DType::Float32, [1, $n]);
foreach (['in' => "$tmp/models/in.bin", 'outside' => "$tmp/outside/out.bin", 'symlink' => "$tmp/client/s.bin"] as $k => $f) {
    $w = Buffer::fromFile($f, 0, $n * $n * 4)->view(DType::Float32, [$n, $n]);
    $g = new Graph(['y' => new MatMul(new Input('x', DType::Float32, [1, $n]), $w)]);
    try { $y = $p->compute($g, ['x' => $x])[0]->to(Buffers\CpuDevice::get())->jsonSerialize(); echo "$k: computed\n"; }
    catch (Throwable $e) { echo "$k: ", str_replace([$tmp, $addr], ['TMP', 'ADDR'], $e->getMessage()), "\n"; }
}
?>
--EXPECT--
without --models: exit 2: skein-node: --models DIR is required: the node serves weight files from its model directories only
in: computed
outside: skein-node n1 serves only weight files under its --models directories (their real paths, symlinks resolved): TMP/outside/out.bin is outside them, and no file of its size and sampled hash is inside
symlink: skein-node n1 serves only weight files under its --models directories (their real paths, symlinks resolved): TMP/client/s.bin is outside them, and no file of its size and sampled hash is inside
