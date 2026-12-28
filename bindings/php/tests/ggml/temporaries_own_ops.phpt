--TEST--
ggml-cuda: the temporaries a plan is refused by (its bound before a run measures them) count what takes the device's pools: ggml's products, not the plugin's own operations (vision.cu's: their scratch is the plan's memory, counted apart) nor the generated kernels (they write their results, which are the graph's values). Counted as products, 2 bytes an element of each operand and of the result, the largest of a training step's (gelu_grad, attention_grad) made a bound that grew with the batch: the chess encoder's step was refused at batch 3072 for 1.16 GB of temporaries that nothing takes. Here a training step of attention and a GELU MLP: its bound is at most what ggml-cuda's products take, a Float32 operand converted to BFloat16 in the pool, the largest [B T, 4 d] (before: 3 times that, gelu_grad's operands and result as a product's)
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Arange, Attention, Gelu, Graph, Input, MatMul, Project, Reshape, Sin, Slice, Sum, Transpose};
[$B, $T, $d, $H] = [128, 64, 256, 4];
$D = intdiv($d, $H);
$det = fn(array $s, float $f) => (new Reshape(new Sin(new Arange(0, array_product($s), 1, DType::Float32) * $f), $s))->compute();
$v = ['x' => $det([$B, $T, $d], 0.37)];
$in = ['x' => new Input('x', DType::Float32, [$B, $T, $d])];
foreach (['qkv' => [$d, 3 * $d], 'bqkv' => [3 * $d], 'o' => [$d, $d], 'w1' => [$d, 4 * $d], 'b1' => [4 * $d], 'w2' => [4 * $d, $d]] as $k => $s) {
    $v[$k] = $det($s, 0.011 + 0.0001 * strlen($k));
    $in[$k] = new Input($k, DType::Float32, $s);
}
$h = $in['x'];
$qkv = new MatMul($h, $in['qkv']) + $in['bqkv'];
$head = fn(int $j) => new Transpose(new Reshape(new Slice($qkv, [[null, null], [null, null], [$j * $d, ($j + 1) * $d]]), [$B, $T, $H, $D]), 1, 2);
$h = $h + new MatMul(new Reshape(new Transpose(new Attention($head(0), $head(1), $head(2)), 1, 2), [$B, $T, $d]), $in['o']);
$h = $h + new MatMul(new Gelu(new MatMul($h, $in['w1']) + $in['b1']), $in['w2']);
$wrt = [];
foreach ($in as $k => $e) if ($k !== 'x') $wrt["d$k"] = $e;
$g = new Graph(Skein\grad(new Sum($h * $h), $wrt));
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
$p->compute($g, $v);
$bound = $p->stats($g)['plans'][0]['backend_info']['temp_bytes'];
$product = 2 * $B * $T * 4 * $d;   // (the largest operand ggml-cuda's products convert: [B T, 4 d], 2 bytes an element)
if (getenv('SHOW')) printf("temporaries' bound %.1f MB, the largest product's conversion %.1f MB\n", $bound / 1e6, $product / 1e6);
echo $bound <= $product + 1e6 ? "the bound is what the products take\n" : sprintf("the bound is %.1f MB, the products take %.1f MB\n", $bound / 1e6, $product / 1e6);
?>
--EXPECT--
the bound is what the products take
