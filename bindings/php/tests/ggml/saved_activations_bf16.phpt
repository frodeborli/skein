--TEST--
ggml-cuda: a training step at matmul precision 'medium' keeps the activations its backward pass reads as autocast has them, BFloat16: a Linear's output with its bias (a fused qkv product, read by attention_grad) and an MLP's pre-activation (read by gelu_grad) in BFloat16 (a copy made in the forward pass, or a generated kernel's result written so), where their Float32 values were held to the backward (twice PyTorch's bytes: the chess encoder held 5.4 GB at batch 512 where eager PyTorch's peak is 4.1). The bound: what PyTorch's autograd saves a layer under BFloat16 autocast (the layer's input for the products, qkv, the attention's output, the pre-activation and the activation, in BFloat16: 28 bytes a token per model dimension) and a little room; before, 43
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\DType;
use Skein\{Arange, Attention, Gelu, Graph, Input, MatMul, Permute, Project, Reshape, Sin, Slice, Sum, Transpose};
[$B, $T, $d, $H] = [64, 64, 256, 4];
$D = intdiv($d, $H);
$det = fn(array $s, float $f) => (new Reshape(new Sin(new Arange(0, array_product($s), 1, DType::Float32) * $f), $s))->compute();
$bytes = function (int $L) use ($B, $T, $d, $H, $D, $det) {
    $v = ['x' => $det([$B, $T, $d], 0.37)];
    $in = ['x' => new Input('x', DType::Float32, [$B, $T, $d])];
    foreach (range(0, $L - 1) as $l)
        foreach (['qkv' => [$d, 3 * $d], 'bqkv' => [3 * $d], 'o' => [$d, $d], 'w1' => [$d, 4 * $d], 'b1' => [4 * $d], 'w2' => [4 * $d, $d]] as $k => $s) {
            $v["$k$l"] = $det($s, 0.011 + 0.001 * $l + 0.0001 * strlen($k));
            $in["$k$l"] = new Input("$k$l", DType::Float32, $s);
        }
    $h = $in['x'];
    foreach (range(0, $L - 1) as $l) {   // (a pre-norm block without its norms: attention of a fused qkv product, a GELU MLP, the residual adds)
        $qkv = new MatMul($h, $in["qkv$l"]) + $in["bqkv$l"];
        $head = fn(int $j) => new Transpose(new Reshape(new Slice($qkv, [[null, null], [null, null], [$j * $d, ($j + 1) * $d]]), [$B, $T, $H, $D]), 1, 2);
        $a = new Reshape(new Transpose(new Attention($head(0), $head(1), $head(2)), 1, 2), [$B, $T, $d]);
        $h = $h + new MatMul($a, $in["o$l"]);
        $h = $h + new MatMul(new Gelu(new MatMul($h, $in["w1$l"]) + $in["b1$l"]), $in["w2$l"]);
    }
    $wrt = [];
    foreach ($in as $k => $e) if ($k !== 'x') $wrt["d$k"] = $e;
    $g = new Graph(Skein\grad(new Sum($h * $h), $wrt));
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], matmulPrecision: 'medium');
    $p->compute($g, $v);
    return $p->stats($g)['plans'][0]['backend_info']['graph_bytes'];
};
$layer = ($bytes(4) - $bytes(2)) / 2;   // (a layer's: what the other values of the step are cancels)
$per = $layer / ($B * $T * $d);
if (getenv('SHOW')) printf("%.1f MB a layer, %.1f bytes a token per model dimension\n", $layer / 1e6, $per);
echo $per <= 30 ? "a layer holds what autocast saves\n" : sprintf("a layer holds %.1f bytes a token per model dimension, autocast saves 28\n", $per);
?>
--EXPECT--
a layer holds what autocast saves
