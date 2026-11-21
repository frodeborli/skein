--TEST--
ggml: set_rows() at indices read on the host (a Generator's slots) is checked on the host before the run (round 85: no guard on the device); a row index of -1 or of the pool's size fails with the index, a valid one writes its row
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, SetRows};
$g = new Graph(['p' => new SetRows(new Input('p', DType::Float32, [4, 3]), new Input('i', DType::Int64, [1]), new Input('r', DType::Float32, [1, 3]))]);
$rows = Buffer::fromString(pack('g*', 7, 8, 9))->view(DType::Float32, [1, 3]);
$out = [];
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $r = [];
    foreach ([2, -1, 4] as $ix) {
        $pool = Buffer::fromString(str_repeat(pack('g', 0), 12))->view(DType::Float32, [4, 3]);
        try {
            $y = (new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, ['p' => $pool, 'i' => Buffer::fromString(pack('q', $ix))->view(DType::Int64, [1]), 'r' => $rows])[0];
            $r[] = "$ix: " . json_encode($y->to(Buffers\CpuDevice::get())->jsonSerialize()[$ix < 0 ? 0 : $ix]);
        } catch (Throwable $e) { $r[] = "$ix: " . (str_contains($e->getMessage(), "row index $ix") && str_contains($e->getMessage(), 'not a row of the pool') ? 'refused' : $e->getMessage()); }
    }
    $out[implode('; ', $r)][] = $d;
}
foreach ($out as $k => $ds) echo "$k\n";
?>
--EXPECT--
2: [7,8,9]; -1: refused; 4: refused
