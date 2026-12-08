--TEST--
placement (archs round 10): a block-quantised weight that a device holds dequantised counts at its dequantised size there (the backend says so:
sk_backend.weight_as_is), under every numerics. ggml-cpu holds K-quants as Float32 under the prefer 'accuracy' (and held them so under any
numerics before): the placement counted their blocks, and qwen3-8b Q4_K_M on ggml-cpu alone (about 4.9 GB estimated, 32 GB made) was
killed by the 40G memory cap while it compiled, after 975 s, where it should have been refused
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cpu:0'); ?>
--INI--
memory_limit=1G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, MatMul, Permute, Project, Quantized};
$N = 4096; $K = 4096;   // Q4_K: 9.4 MB; Float32 67.1 MB
mt_srand(3);
$row = ''; for ($i = 0; $i < $K / 256 * 144; $i++) $row .= chr(mt_rand(0, 0x3b));
$bytes = str_repeat($row, $N);
$W = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), 'q4_k', [$N, $K]);
$x = new Input('x', DType::Float32, [1, $K]);
$g = new Graph(['y' => new MatMul(new Cast(new Cast($x, 'q8_1'), DType::Float32), new Permute(new Cast($W, DType::Float32), [1, 0]))]);
$in = ['x' => Buffer::fromString(str_repeat(pack('f', 0.5), $K))->view(DType::Float32, [1, $K])];
// (first: a weight made once is shared by the plans that read it later) 40 MB left in the process (its cgroup's cap, as the test hook has it): room for the blocks, not the Float32 copy: refused, nothing made
putenv('SKEIN_TEST_HOST_LEFT=40000000');
foreach (['speed', 'accuracy'] as $prefer) {
    $p = new Project(backend: 'auto', numerics: 'mixed', prefer: $prefer, options: ['devices' => ['ggml:ggml-cpu:0']]);
    try { $p->compute($g, $in); echo "40 MB left, prefer $prefer: ran\n"; }
    catch (Skein\DoesNotFitException $e) { echo "40 MB left, prefer $prefer: refused\n"; }
}
putenv('SKEIN_TEST_HOST_LEFT');
foreach (['speed', 'accuracy'] as $prefer) {
    $p = new Project(backend: 'auto', numerics: 'mixed', prefer: $prefer, options: ['devices' => ['ggml:ggml-cpu:0']]);
    $est = array_sum(array_column($p->placement($g, $in)['stages'], 'weights'));
    $p->compute($g, $in);
    $held = $p->memory()['graphs'][0]['memory']['ggml:ggml-cpu:0']['weights'] ?? -1;
    printf("prefer %s: estimated %s, held %s\n", $prefer, $est > 6e7 ? 'Float32' : ($est < 1e7 ? 'blocks' : $est), $held > 6e7 ? 'Float32' : ($held > 0 && $held < 1e7 ? 'blocks' : $held));
}
?>
--EXPECT--
40 MB left, prefer speed: ran
40 MB left, prefer accuracy: refused
prefer speed: estimated blocks, held blocks
prefer accuracy: estimated Float32, held Float32
