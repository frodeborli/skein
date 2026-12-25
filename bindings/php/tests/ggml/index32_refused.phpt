--TEST--
ggml: (issue #27) a value an operation makes of 2^31 elements or more is refused with its reason, never run (ggml's kernels index with 32 bits: NaN or an illegal memory access); one just below runs
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{BroadcastTo, Graph, Input, Project, Sum};

$a = new Input('a', DType::Float32, [2, 1024]);
$in = ['a' => Buffer::fromString(str_repeat(pack('f', 1.0), 2048))->view(DType::Float32, [2, 1024])];
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
// 2 * 1024 * 1048577 = 2^31 + 2048 elements: made by a broadcast and an operation on it
foreach ([1048577, 1000] as $n) {
    $g = new Graph(['y' => new Sum(new BroadcastTo($a, [$n, 2, 1024]) * 2.0, 0)]);
    try {
        $r = json_encode($p->compute($g, $in)[0]->to(Buffers\CpuDevice::get())->jsonSerialize()[1][1023]);
        echo $n, ': ', $r, "\n";
    } catch (Throwable $e) {
        echo $n, ': ', preg_match('/32 bits/', $e->getMessage()) ? 'refused: 32 bits' : 'other: ' . substr($e->getMessage(), 0, 200), "\n";
    }
}
?>
--EXPECT--
1048577: refused: 32 bits
1000: 2000
