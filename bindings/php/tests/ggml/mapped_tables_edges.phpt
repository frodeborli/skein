--TEST--
ggml (round 96): a table of 64 MiB mapped for the device (looked up in only) whose last page holds the start of another weight of the same buffer (a product's): that weight's upload starts in the registered range and ends past it, which CUDA refused ("invalid argument", SmolLM2's ONNX initializers in one buffer); an input that straddles the table's end, and a second plan's upload of the weight while the first holds the table mapped; the plugin's copies go a piece at a time, never across a registered range's edge. Results as the reference backend's
--SKIPIF--
<?php if (!extension_loaded('skein') || !array_filter(Skein\backends()['ggml'] ?? [], fn($d) => str_starts_with($d, 'ggml-cuda'))) die('skip needs ggml-cuda'); ?>
--INI--
memory_limit=2G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Take, MatMul, Add, Reshape};
$V = 16384; $H = 1024; $W = 64;
$off = 96;   // (the table starts 96 bytes into the buffer: it ends 96 bytes into a page, where the weight after it starts)
$tab = $V * $H * 4;
$bytes = str_repeat("\0", $off);
$row = ''; for ($j = 0; $j < $H; $j++) $row .= pack('g', sin($j * 0.01));
$bytes .= str_repeat($row, $V);   // (every row alike but for the scale below)
$w = ''; for ($i = 0; $i < $H * $W; $i++) $w .= pack('g', cos($i * 0.003) * 0.01);
$bytes .= $w;
$buf = Buffer::fromString($bytes)->readOnly();
$table = $buf->view(DType::Float32, [$V, $H], null, $off);
$weight = $buf->view(DType::Float32, [$H, $W], null, $off + $tab);
$ids = new Input('ids', DType::Int64, [4]);
$x = new Input('x', DType::Float32, [4, $H]);
$g = new Graph(['y' => new MatMul(new Add(new Take($table, $ids, 0), $x), $weight)]);
$in = ['ids' => Buffer::fromString(pack('q*', 0, 5, 16383, 77))->view(DType::Int64, [4]), 'x' => Buffer::fromString(str_repeat(pack('g', 0.5), 4 * $H))->view(DType::Float32, [4, $H])];
$want = (new Skein\Project(backend: 'reference'))->compute($g, $in)[0]->jsonSerialize();
$bad = [];
foreach (array_filter(Skein\backends()['ggml'], fn($d) => str_starts_with($d, 'ggml-cuda')) as $dev) {
    $p = new Skein\Project(backend: 'ggml', options: ['device' => $dev]);
    $got = $p->compute($g, $in)[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
    foreach ($got as $r => $vals) foreach ($vals as $c => $v) if (abs($v - $want[$r][$c]) > 1e-3 * max(1.0, abs($want[$r][$c]))) { $bad[] = "$dev [$r][$c] $v want {$want[$r][$c]}"; break 2; }
    if (!str_contains($p->explain($g), 'the table mapped for the device')) $bad[] = "$dev: the table is not mapped (the test would not test the edge)";
    // with the table mapped ($p's plan holds it), another plan uploads the weight after it, and an input starts in the table's last page too
    $g2 = new Graph(['z' => new MatMul(new Input('x', DType::Float32, [4, $H]), $weight)]);
    $in2 = ['x' => $buf->view(DType::Float32, [4, $H], null, $off + $tab - 4 * $H * 2)];   // (rows that straddle the table's end: the last two of it and the weight's first two)
    $want2 = (new Skein\Project(backend: 'reference'))->compute($g2, $in2)[0]->jsonSerialize();
    $got2 = (new Skein\Project(backend: 'ggml', options: ['device' => $dev]))->compute($g2, $in2)[0]->to(Buffers\CpuDevice::get())->jsonSerialize();
    foreach ($got2 as $r => $vals) foreach ($vals as $c => $v) if (abs($v - $want2[$r][$c]) > 1e-3 * max(1.0, abs($want2[$r][$c]))) { $bad[] = "$dev second plan [$r][$c] $v want {$want2[$r][$c]}"; break 2; }
}
echo $bad ? implode("\n", $bad) . "\n" : "every ggml-cuda device: as the reference, the table mapped\n";
?>
--EXPECT--
every ggml-cuda device: as the reference, the table mapped
