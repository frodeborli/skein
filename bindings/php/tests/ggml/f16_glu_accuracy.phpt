--TEST--
ggml (widen round 6): under prefer 'accuracy' a Float16 silu(a) * b rounds the silu to Float16 before the product, as the decomposition does,
whether the silu is read once (where ggml's GLU kernel, which keeps it unrounded, may take the pair under fused kernels) or kept as well; a
Float16 training step gave other losses with activation checkpointing than without (the checkpointed layer read its silu once)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../helpers.inc';
use Buffers\DType;
use Skein\{Graph, Input, Mul, Silu};
$n = 4099;
$a = new Input('a', DType::Float16, [$n]);
$b = new Input('b', DType::Float16, [$n]);
$vals = ['a' => T(DType::Float16, [$n], array_map(fn($i) => (($i * 37) % 1009 - 504) / 61.0, range(0, $n - 1))),
         'b' => T(DType::Float16, [$n], array_map(fn($i) => (($i * 53) % 997 - 498) / 83.0, range(0, $n - 1)))];
$once = new Graph(['y' => new Mul(new Silu($a), $b)]);
$s = new Silu($a);
$kept = new Graph(['y' => new Mul($s, $b), 's' => $s]);
$bad = [];
foreach (Skein\backends()['ggml'] ?? [] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $p = new Skein\Project(backend: 'ggml', options: ['device' => $d], prefer: 'accuracy');
    $host = fn($t) => ($t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get()))->toArray();
    $y1 = $host($p->compute($once, $vals)[0]);
    $y2 = $host($p->compute($kept, $vals)[0]);
    if ($y1 !== $y2) $bad[] = "$d: " . count(array_diff_assoc($y1, $y2)) . " of $n differ";
}
echo $bad ? implode("\n", $bad) : 'the silu rounded either way on every device', "\n";
?>
--EXPECT--
the silu rounded either way on every device
