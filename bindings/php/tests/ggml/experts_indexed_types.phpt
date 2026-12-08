--TEST--
ggml (archs round 10): the products of a mixture's chosen experts (a Q8_1 activation's product with take()n experts) are ggml's indexed product
(mul_mat_id, reading the chosen experts where they are) on ggml-cpu for every weight type whose ggml-cpu product quantises the activation to Q8_0
or Q8_1 (ggml-cpu's type traits: the same q and d as the program's), and gathered and dequantised for the others (K-quants: Q8_K; Float16,
BFloat16); every result as the reference's. The rule was a list of five types: gpt-oss's MXFP4 experts were gathered and dequantised to
Float32 every token, 5.6 s a decode step of gpt-oss-20b on ggml-cpu. Under the numerics 'mixed' (what 'auto' is on ggml-cpu under the prefer
'speed') the K-quants too, with ggml's Q8_K activation (near the reference's), unless the plan prefers accuracy or is deterministic
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Cast, Graph, Input, MatMul, Permute, Project, Quantized, Take};
mt_srand(5);
$E = 4; $N = 32; $K = 256; $k = 2;
// block bytes per type ([block elements, bytes]); every byte below 0x3c: the Float16 / Float8 scales small and positive, E8M0's small
$types = ['q4_0' => [32, 18], 'q4_1' => [32, 20], 'q5_0' => [32, 22], 'q8_0' => [32, 34], 'q4_k' => [256, 144], 'q5_k' => [256, 176], 'q6_k' => [256, 210],
    'iq4_nl' => [32, 18], 'mxfp4' => [32, 17], 'nvfp4' => [64, 36], 'q2_0' => [64, 18], 'q1_0' => [128, 18], 'float16' => null, 'bfloat16' => null];
$ids = Buffer::fromString(pack('q*', 3, 1))->view(DType::Int64, [$k]);
$x = new Input('x', DType::Float32, [1, 1, $K]);
$a = new Cast(new Cast($x, 'q8_1'), DType::Float32);
$in = ['x' => nop_rand([1, 1, $K], 1.0), 'ids' => $ids];
foreach ($types as $t => $blk) {
    if ($blk) {
        $bytes = ''; for ($i = 0; $i < $E * $N * $K / $blk[0] * $blk[1]; $i++) $bytes .= chr(mt_rand(0, 0x3b));
        $W = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), $t, [$E, $N, $K]);
    } else {
        $dt = $t === 'float16' ? DType::Float16 : DType::BFloat16;
        $W = (new Cast(Buffer::fromString(pack('f*', ...array_map(fn() => mt_rand(-1000, 1000) / 1000, range(1, $E * $N * $K))))->view(DType::Float32, [$E, $N, $K]), $dt))->value();
    }
    $g = new Graph(['y' => new MatMul($a, new Permute(new Cast(new Take($W, new Input('ids', DType::Int64, [$k]), 0), DType::Float32), [0, 2, 1]))]);
    $want = nop_flat((new Project(backend: 'reference'))->compute($g, $in)[0]);
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cpu:0']);
    $got = nop_flat($p->compute($g, $in)[0]);
    $d = 0; $m = 0; foreach ($want as $i => $v) { $d = max($d, abs($v - $got[$i])); $m = max($m, abs($v)); }
    $indexed = $p->stats($g)['plans'][0]['backend_info']['indexed_products'] ?? 0;
    printf("%s: %s, %s\n", $t, $indexed ? 'indexed' : 'gathered', $d <= 1e-4 * $m ? 'as the reference' : "differs by $d of $m");
}
// (archs round 10) the K-quants under the numerics 'mixed' (what 'auto' is on ggml-cpu under the prefer 'speed'): ggml's Q8_K activation, dense
// and indexed alike, near the reference's product; under the prefer 'accuracy', or deterministic, the Float32 path as above
foreach (['q4_k', 'q6_k', 'q4_0'] as $t) {
    $blk = $types[$t];
    $bytes = ''; for ($i = 0; $i < $E * $N * $K / $blk[0] * $blk[1]; $i++) $bytes .= chr(mt_rand(0, 0x3b));
    $W = new Quantized(Buffer::fromString($bytes, false)->view(DType::UInt8, [strlen($bytes)]), $t, [$E, $N, $K]);
    $g = new Graph(['y' => new MatMul($a, new Permute(new Cast(new Take($W, new Input('ids', DType::Int64, [$k]), 0), DType::Float32), [0, 2, 1]))]);
    $want = nop_flat((new Project(backend: 'reference'))->compute($g, $in)[0]);
    foreach (['mixed' => [], 'mixed, accuracy' => ['prefer' => 'accuracy'], 'mixed, deterministic' => ['deterministic' => true]] as $label => $args) {
        $p = new Project(...($args + ['backend' => 'ggml', 'numerics' => 'mixed', 'options' => ['device' => 'ggml-cpu:0']]));
        $got = nop_flat($p->compute($g, $in)[0]);
        $d = 0; $m = 0; foreach ($want as $i => $v) { $d = max($d, abs($v - $got[$i])); $m = max($m, abs($v)); }
        $indexed = $p->stats($g)['plans'][0]['backend_info']['indexed_products'] ?? 0;
        printf("%s %s: %s, %s\n", $t, $label, $indexed ? 'indexed' : 'gathered', $d <= 1e-4 * $m ? 'as the reference' : ($d <= 1e-2 * $m ? 'within 1% of the largest value' : sprintf('%.2g of the largest', $d / $m)));
    }
}
?>
--EXPECT--
q4_0: indexed, as the reference
q4_1: indexed, as the reference
q5_0: indexed, as the reference
q8_0: indexed, as the reference
q4_k: gathered, as the reference
q5_k: gathered, as the reference
q6_k: gathered, as the reference
iq4_nl: indexed, as the reference
mxfp4: indexed, as the reference
nvfp4: indexed, as the reference
q2_0: indexed, as the reference
q1_0: indexed, as the reference
float16: gathered, as the reference
bfloat16: gathered, as the reference
q4_k mixed: indexed, within 1% of the largest value
q4_k mixed, accuracy: gathered, as the reference
q4_k mixed, deterministic: gathered, as the reference
q6_k mixed: indexed, within 1% of the largest value
q6_k mixed, accuracy: gathered, as the reference
q6_k mixed, deterministic: gathered, as the reference
q4_0 mixed: indexed, as the reference
q4_0 mixed, accuracy: indexed, as the reference
q4_0 mixed, deterministic: indexed, as the reference
