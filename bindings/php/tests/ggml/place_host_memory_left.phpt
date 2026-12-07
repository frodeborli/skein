--TEST--
placement (widen round 10): a host target (ggml-cpu) may take what the process may still have (under its cgroup's memory limit; round 11: what it
holds less its page cache, and not the system's MemAvailable) and the program's inputs already in host memory: a program larger than that is refused
before anything is allocated (DoesNotFitException), not killed at the limit. A Qwen3-0.6B training step's CPU stage, estimated at 33 GB on a
host target of 64.7 GB while the process ran under a 40 GB limit, was killed (runs/widen/r10/q-split4.out). SKEIN_TEST_HOST_LEFT: the test hook
for what is left
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
$N = 2048;
$x = Buffer::fromString(str_repeat(pack('g', 0.5), $N * $N))->view(DType::Float32, [$N, $N]);   // 16 MB in host memory
$in = new Input('x', DType::Float32, [$N, $N]);
$g = fn() => new Graph(['y' => (($in * 2.0 + 1.0) * 3.0 - $in) * 0.5]);
putenv('SKEIN_TEST_HOST_LEFT=' . 8 * 1024 * 1024);   // 8 MB left beside the 16 MB input
try {
    (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->compute($g(), ['x' => $x]);
    echo "ran\n";
} catch (Skein\DoesNotFitException $e) {
    echo "refused: ", str_contains($e->getMessage(), 'ggml:ggml-cpu:0') ? 'names the device' : $e->getMessage(), "\n";
}
putenv('SKEIN_TEST_HOST_LEFT=' . 1024 * 1024 * 1024);
[$y] = array_values((new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]))->compute($g(), ['x' => $x]));
echo "with 1 GB left: ", $y[5][7], "\n";
?>
--EXPECT--
refused: names the device
with 1 GB left: 2.75
