--TEST--
ggml: (archs round 6) a skein-node takes a block-quantised table that is a view of a weight file as whole blocks: sized at one byte a weight, a Q5_0 table at the end of its file (22 bytes a 32 weights) was refused as "a captured tensor past the end of the file" (the quantised embedding of Nemotron-H 4B); rows looked up on the node equal those looked up here
--SKIPIF--
<?php require __DIR__ . '/node.inc'; node_skipif(); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/node.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Quantized, Take, Cast};

$tmp = sys_get_temp_dir() . '/skein-node-quant-' . getmypid();
@mkdir("$tmp/models", 0777, true);
$tmp = realpath($tmp);
register_shutdown_function(function () use ($tmp) { @unlink("$tmp/models/table.bin"); @rmdir("$tmp/models"); @rmdir($tmp); });
$secret = node_secret();
[$proc, $addr, $log] = node_start($secret, ['--models', "$tmp/models"]);
node_client($addr, $secret);
[$R, $C] = [64, 96];
$bytes = '';   /* Q5_0 blocks: a Float16 scale, 4 bytes of fifth bits, 16 bytes of nibbles */
for ($b = 0; $b < $R * $C / 32; $b++) {
    $bytes .= pack('v', 0x2400 + ($b % 16)) . pack('V', (0x9E3779B1 * ($b + 1)) & 0xFFFFFFFF);   /* (scales about 0.25 .. 0.3) */
    for ($j = 0; $j < 16; $j++) $bytes .= chr(($b * 7 + $j * 13) & 0xFF);
}
file_put_contents("$tmp/models/table.bin", $bytes);   /* (the table is the whole file: it ends where the file ends) */
$view = fn() => Buffer::fromFile("$tmp/models/table.bin", 0, strlen($bytes))->view(DType::UInt8, [strlen($bytes)]);
$ids = Buffer::fromString(pack('l*', 5, 63, 0, 17))->view(DType::Int32, [4]);
$g = new Graph(['y' => new Cast(new Take(new Quantized($view(), 'q5_0', [$R, $C]), new Input('ids', DType::Int32, [4]), 0), DType::Float32)]);
$want = (new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']))->compute($g, ['ids' => $ids])[0]->toArray();
$got = (new Project(backend: 'node', options: ['device' => 'n1/ggml-cpu:0']))->compute($g, ['ids' => $ids])[0]->to(Buffers\CpuDevice::get())->toArray();
echo count($got), ' rows of ', count($got[0]), ': ', $got === $want ? 'equal' : 'DIFFERENT', "\n";
?>
--EXPECT--
4 rows of 96: equal
