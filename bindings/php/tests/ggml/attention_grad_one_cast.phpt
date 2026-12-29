--TEST--
ggml-cuda (compiler 4): under autocast the attention gradient's dq, dk and dv (BFloat16 values: its sums in Float32 in the kernel) are
stored as BFloat16, as torch's flash backward stores them, and the two products that read them (dx's and dW's) read them with no
conversion: asking dW beside dx adds its product and nothing else. Held in Float32, the chess step (512 wide, 256 rows of 128) converted
each layer's [32768, 1536] qkv gradient twice: 2 x 358 us a layer on the 3090
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../grad.inc';
use Buffers\DType;
use Skein\{Attention, Cast, Graph, Input, MatMul, Mul, Permute, Project, Reshape, Slice, Sum};
mt_srand(11);
$B = 4; $T = 64; $H = 4; $hd = 32; $D = $H * $hd;
$v = ['x' => (new Cast(gfd_rand([$B, $T, $D], 1.0), DType::Float32))->compute(), 'w' => (new Cast(gfd_rand([$D, 3 * $D], 0.08), DType::Float32))->compute(),
      'r' => (new Cast(gfd_rand([$B, $T, $D], 1.0), DType::Float32))->compute()];
$I = []; foreach ($v as $k => $t) $I[$k] = new Input($k, DType::Float32, $t->shape->toArray());
$qkv = new MatMul($I['x'], $I['w']);
$part = fn(int $k) => new Permute(new Reshape(new Slice($qkv, [[null, null], [null, null], [$k * $D, ($k + 1) * $D]]), [$B, $T, $H, $hd]), [0, 2, 1, 3]);
$a = new Reshape(new Permute(new Attention($part(0), $part(1), $part(2), null, null, true), [0, 2, 1, 3]), [$B, $T, $D]);
$loss = new Sum(new Mul($a, $I['r']));
/* (the nodes that compute: asking dW beside dx adds its product and nothing else when the two share dqkv's conversion) */
$computing = function (Graph $gr) use ($v) {
    $q = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);   /* (the default 'medium': autocast) */
    $out = $q->compute($gr, array_intersect_key($v, $gr->inputs));
    $j = json_encode($q->stats($gr));
    preg_match_all('/"computing_nodes":(\d+)/', $j, $m);
    preg_match_all('/"attn_grad_bf16":(\d+)/', $j, $b);
    return [array_sum(array_map('intval', $m[1])), $out, array_sum(array_map('intval', $b[1]))];
};
$g = new Graph(Skein\grad($loss, ['x' => $I['x'], 'w' => $I['w']]));
[$both, $got, $b16] = $computing($g);
[$dx] = $computing(new Graph(Skein\grad($loss, ['x' => $I['x']])));
echo $both - $dx === 1 ? "dW beside dx: one node more, its product\n" : "dW beside dx: " . ($both - $dx) . " nodes more\n";
echo $b16 >= 1 ? "dq, dk and dv stored as BFloat16\n" : "dq, dk and dv not stored as BFloat16\n";
$want = array_map('gfd_flat', (new Project(backend: 'reference'))->compute($g, $v));
foreach (array_combine(['x', 'w'], array_keys($want)) as $name => $k) {
    $gk = gfd_flat($got[$k]->buffer->device->hostAccessible ? $got[$k] : $got[$k]->to(Buffers\CpuDevice::get()));
    $sc = max(array_map('abs', $want[$k])); $d = 0.0; foreach ($want[$k] as $e => $z) $d = max($d, abs($z - $gk[$e]));
    echo $d <= 3e-2 * $sc ? "d$name within BFloat16's rounding of the reference's\n" : sprintf("d%s %.4g off (scale %.4g)\n", $name, $d, $sc);
}
?>
--EXPECT--
dW beside dx: one node more, its product
dq, dk and dv stored as BFloat16
dx within BFloat16's rounding of the reference's
dw within BFloat16's rounding of the reference's
