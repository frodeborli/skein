--TEST--
ggml (round 101): a prompt's rows of a block-quantised table looked up on the host are gathered and dequantised over threads (Float32 and Float16 rows): bit for bit the reference's, every row in its place
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../lookup_tables.inc';
use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, Project, Take};

$q = lt_q8_table(1000, 256);
$n = 700;   // (700 rows of 256: past the one-thread work of the gather)
mt_srand(3);
$ids = []; for ($i = 0; $i < $n; $i++) $ids[] = mt_rand(-1000, 999);
$in = ['tokens' => Buffer::fromString(pack('q*', ...$ids))->view(DType::Int64, [$n])];
$bad = [];
foreach ([DType::Float32, DType::Float16] as $dt) {
    $g = new Graph(['h' => new Take(new Cast($q, $dt), new Input('tokens', DType::Int64, [$n]), 0) * 2.0]);
    $ref = (new Project(backend: 'reference'))->compute($g, $in)[0]->buffer->toString();
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        $out = (new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, $in)[0];
        if (!$out->buffer->device->hostAccessible) $out = $out->to(Buffers\CpuDevice::get());
        if ($out->buffer->toString() !== $ref) $bad[] = "$d {$dt->name}";
    }
}
echo $bad ? 'DIFFER: ' . implode(', ', $bad) . "\n" : "every device, Float32 and Float16 rows: the reference's bit for bit\n";
?>
--EXPECT--
every device, Float32 and Float16 rows: the reference's bit for bit
