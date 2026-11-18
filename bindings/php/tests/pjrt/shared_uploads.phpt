--TEST--
pjrt: a read-only captured tensor is uploaded once and found again by its address, which is safe because the plans that read the upload hold the tensor (regression, rounds 23-24: a freed tensor's memory reused by a new tensor of the same size found the old upload: rope's frequency tables of another theta, the named_ops flake). Read-only memory must not change while it is captured.
--SKIPIF--
<?php if (!extension_loaded('skein') || empty(Skein\backends()['pjrt'])) die('skip no PJRT plugin (SKEIN_PJRT_PLUGIN)'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use Skein\Rope;
$x = new Input('x', DType::Float32, [4]);
$one = Buffer::fromString(pack('g*', 1, 1, 1, 1))->view(DType::Float32, [4]);
/* tensors of one size made and dropped in turn, each in a graph of one structure (one compiled executable): every result is its own tensor's */
$bad = 0;
for ($i = 0; $i < 300; $i++) {
    $t = Buffer::fromString(pack('g*', $i, $i + 1, $i + 2, $i + 3))->readOnly()->view(DType::Float32, [4]);
    $r = (new Skein\Project(backend: 'pjrt'))->compute((new Graph(['y' => $x * $t])), ['x' => $one])[0]->to(Buffers\CpuDevice::get())->toArray();
    if ($r !== [(float)$i, (float)($i + 1), (float)($i + 2), (float)($i + 3)]) $bad++;
    unset($t, $r);
}
echo "$bad of 300 wrong\n";
/* the flake's case: ropes of other thetas one after another (their tables: read-only tensors of 64 bytes, made by the decomposition) */
mt_srand(1);
$v = Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand(-1000, 1000) / 1000, range(1, 4 * 5 * 32))))->view(DType::Float32, [1, 4, 5, 32]);
$p = Buffer::fromString(pack('q*', 0, 7, 513, 1000, 4096))->view(DType::Int64, [5]);
$worst = 0.0;
foreach ([10000.0, 500000.0, 1e6, 20000.0, 10000.0, 500000.0] as $theta) {
    $g = new Graph(['y' => new Rope(new Input('v', DType::Float32, [1, 4, 5, 32]), new Input('p', DType::Int64, [5]), $theta, 32)]);
    $a = (new Skein\Project(backend: 'pjrt'))->compute($g, ['v' => $v, 'p' => $p])[0]->to(Buffers\CpuDevice::get())->toArray();
    $b = (new Skein\Project(backend: 'reference'))->compute($g, ['v' => $v, 'p' => $p])[0]->toArray();
    $fa = []; array_walk_recursive($a, function ($q) use (&$fa) { $fa[] = $q; });
    $fb = []; array_walk_recursive($b, function ($q) use (&$fb) { $fb[] = $q; });
    foreach ($fa as $j => $q) $worst = max($worst, abs($q - $fb[$j]));
}
echo 'ropes of six thetas: ', $worst < 1e-2 ? 'as the reference' : "off by $worst", "\n";
?>
--EXPECT--
0 of 300 wrong
ropes of six thetas: as the reference
