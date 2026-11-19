--TEST--
ggml: integer arithmetic runs in Float32 only where it is proven within 2^24 (round 73): an Int64 input is taken within the largest bound that proves its arithmetic (2^22 for x + 1; a value past it is an exception when uploaded, never a rounded result), x * 5000001 is refused (ggml alone: cannot run; placed with the host: exact there)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\{Add, Mul};
$x = new Input('x', DType::Int64, [3]);
$ids = fn(array $v) => ['x' => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [3])];
$vals = fn($t) => array_values(unpack('q*', $t->to(Buffers\CpuDevice::get())->buffer->toString()));
$bad = [];
foreach (Skein\backends()['ggml'] as $name) {
    $p = new Project(backend: 'ggml', options: ['device' => $name]);
    $add = new Graph(['y' => new Add($x, 1)]);
    $got = $vals($p->compute($add, $ids([1, -4194304, 4194304]))[0]);
    if ($got !== [2, -4194303, 4194305]) $bad[] = "$name x + 1: " . json_encode($got);
    try { $p->compute($add, $ids([1, 2, 4194305])); $bad[] = "$name x + 1 of 4194305: no error"; }
    catch (Throwable $e) { if (!str_contains($e->getMessage(), 'holds 4194305 (element 2), past 2^22')) $bad[] = "$name x + 1 of 4194305: " . $e->getMessage(); }
    $mul = new Graph(['y' => new Mul($x, 5000001)]);
    try { $p->compute($mul, $ids([1, 2, 3])); $bad[] = "$name x * 5000001 on ggml alone: no error"; }
    catch (Throwable $e) { if (!str_contains($e->getMessage(), 'not proven within 2^24')) $bad[] = "$name x * 5000001 on ggml alone: " . $e->getMessage(); }
    $both = new Project(backend: 'auto', options: ['devices' => ["ggml:$name", 'reference:cpu']]);
    $got = $vals($both->compute($mul, $ids([7, -7, 1]))[0]);
    if ($got !== [35000007, -35000007, 5000001]) $bad[] = "$name x * 5000001 placed with the host: " . json_encode($got);
}
echo $bad ? implode("\n", $bad) . "\n" : "x + 1 on ggml, an input past 2^22 an exception; x * 5000001 refused, exact on the host\n";
?>
--EXPECT--
x + 1 on ggml, an input past 2^22 an exception; x * 5000001 refused, exact on the host
