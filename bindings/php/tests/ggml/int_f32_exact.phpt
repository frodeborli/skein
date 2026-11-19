--TEST--
ggml: integer arithmetic runs in Float32 only where it is proven within 2^24 (round 73): an Int64 input is taken within 2^23 (x + 1 runs, a value past it is an exception when uploaded, never a rounded result), x * 3 is refused (ggml alone: cannot run; placed with the host: exact there)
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
    $got = $vals($p->compute($add, $ids([1, -8388608, 8388608]))[0]);
    if ($got !== [2, -8388607, 8388609]) $bad[] = "$name x + 1: " . json_encode($got);
    try { $p->compute($add, $ids([1, 2, 8388609])); $bad[] = "$name x + 1 of 8388609: no error"; }
    catch (Throwable $e) { if (!str_contains($e->getMessage(), 'holds 8388609 (element 2), past 2^23')) $bad[] = "$name x + 1 of 8388609: " . $e->getMessage(); }
    $mul = new Graph(['y' => new Mul($x, 3)]);
    try { $p->compute($mul, $ids([1, 2, 3])); $bad[] = "$name x * 3 on ggml alone: no error"; }
    catch (Throwable $e) { if (!str_contains($e->getMessage(), 'not proven within 2^24')) $bad[] = "$name x * 3 on ggml alone: " . $e->getMessage(); }
    $both = new Project(backend: 'auto', options: ['devices' => ["ggml:$name", 'reference:cpu']]);
    $got = $vals($both->compute($mul, $ids([5592407, -5592407, 1]))[0]);
    if ($got !== [16777221, -16777221, 3]) $bad[] = "$name x * 3 placed with the host: " . json_encode($got);
}
echo $bad ? implode("\n", $bad) . "\n" : "x + 1 on ggml, an input past 2^23 an exception; x * 3 refused, exact on the host\n";
?>
--EXPECT--
x + 1 on ggml, an input past 2^23 an exception; x * 3 refused, exact on the host
