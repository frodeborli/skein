--TEST--
ggml: (archs round 6) a skein-node checks a program whose products read several block-quantised weights of different shapes: the node has no weight bytes to key the dequantised weights by, and every product took the first one's (a reshape ggml asserts on aborted the node; the Nemotron-H 30B's 512-token prefill); the products equal those run here
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Quantized, Cast, MatMul, Permute};

$tmp = sys_get_temp_dir() . '/skein-node-qprod-' . getmypid();
@mkdir("$tmp/models", 0777, true);
$tmp = realpath($tmp);
register_shutdown_function(function () use ($tmp) { @unlink("$tmp/models/w.bin"); @rmdir("$tmp/models"); @rmdir($tmp); });
$secret = node_secret();
[$proc, $addr, $log] = node_start($secret, ['--models', "$tmp/models"]);
node_client($addr, $secret);
$K = 64;
$bytes = '';   /* Q5_0 blocks: a Float16 scale, 4 bytes of fifth bits, 16 bytes of nibbles */
$blocks = fn(int $n) => (function () use ($n) {
    $s = '';
    for ($b = 0; $b < $n; $b++) {
        $s .= pack('v', 0x2400 + ($b % 16)) . pack('V', (0x9E3779B1 * ($b + 1)) & 0xFFFFFFFF);
        for ($j = 0; $j < 16; $j++) $s .= chr(($b * 7 + $j * 13) & 0xFF);
    }
    return $s;
})();
$sizes = [96, 32, 64];   /* (rows of three weights of one file) */
$off = [];
foreach ($sizes as $n) { $off[] = strlen($bytes); $bytes .= $blocks($n * $K / 32); }
file_put_contents("$tmp/models/w.bin", $bytes);
$outs = [];
$in = new Input('x', DType::Float32, [5, $K]);
foreach ($sizes as $i => $n) {
    $w = Buffer::fromFile("$tmp/models/w.bin", $off[$i], $n * $K / 32 * 22)->view(DType::UInt8, [$n * $K / 32 * 22]);
    $outs["y$i"] = new MatMul($in, new Permute(new Cast(new Quantized($w, 'q5_0', [$n, $K]), DType::Float32), [1, 0]));
}
$g = new Graph($outs);
$x = Buffer::fromString(pack('f*', ...array_map(fn($i) => ($i % 7) / 4 - 0.5, range(0, 5 * $K - 1))))->view(DType::Float32, [5, $K]);
$want = (new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->compute($g, ['x' => $x]);
try { $got = (new Project(backend: 'node', options: ['device' => 'n1/ggml-cpu:0']))->compute($g, ['x' => $x]); }
catch (Throwable $e) { echo get_class($e), ': ', substr($e->getMessage(), 0, 100), "\n"; $got = null; }
foreach ($sizes as $i => $n) {
    $a = $want[$i]->toArray(); $b = $got ? $got[$i]->to(Buffers\CpuDevice::get())->toArray() : null;
    echo count($a), 'x', count($a[0]), ': ', $a === $b ? 'equal' : 'DIFFERENT', "\n";
}
echo 'node up: ', proc_get_status($proc)['running'] ? 'yes' : 'no', "\n";
?>
--EXPECT--
5x96: equal
5x32: equal
5x64: equal
node up: yes
