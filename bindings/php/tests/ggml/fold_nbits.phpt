--TEST--
ggml: (ternary round 5) a 4-bit product (matmul_nbits) whose weight is a reorder of a mapped one (Qwen3.5's tiled value heads: a take of the file's 4-bit values) runs as one product of captured tensors (5 operations: x, the three weights, the product): the reorder is folded before the backend says what it claims. Folded after, the take made the plugin refuse the product, which was decomposed into a dense one (Qwen3.8-27B AWQ asked for 34 GB on the 3090)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml']) || getenv('SKEIN_NO_FOLD')) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Input, Graph, MatMulNbits, Reshape, Take};

[$n, $k, $block] = [64, 128, 32];
$ro = fn(string $bytes, DType $dt, array $shape) => Buffer::fromString($bytes)->readOnly()->view($dt, $shape);
mt_srand(5);
$rand = fn(int $n) => implode('', array_map(fn() => chr(mt_rand(0, 255)), range(1, $n)));
$b = $ro($rand($n * $k / 2), DType::UInt4, [$n, $k]);
$scales = Tensor::fromArray(array_map(fn($i) => array_map(fn($j) => 0.01 * (1 + ($i + $j) % 7), range(0, $k / $block - 1)), range(0, $n - 1)), DType::Float16);
$scales = $ro($scales->buffer->toString(), DType::Float16, [$n, $k / $block]);
$zeros = $ro($rand($n * $k / $block / 2), DType::UInt4, [$n, $k / $block]);
$order = [1, 0, 3, 2];   // blocks of 16 rows
$idx = $ro(pack('q*', ...$order), DType::Int64, [4]);
$reordered = new Reshape(new Take(new Reshape($b, [1, 4, 16 * $k]), $idx, 1), [$n, $k]);
$zr = new Reshape(new Take(new Reshape($zeros, [1, 4, 16 * $k / $block]), $idx, 1), [$n, $k / $block]);
$sr = new Reshape(new Take(new Reshape($scales, [1, 4, 16 * $k / $block]), $idx, 1), [$n, $k / $block]);
$x = new Input('x', DType::Float16, [3, $k]);
$folded = new Graph(['y' => new MatMulNbits($x, $reordered, $sr, $zr, $n, $k, $block)]);
$p = new Skein\Project(backend: 'ggml', options: ['device' => getenv('SKEIN_TEST_DEVICE') ?: (isset(array_flip(Skein\backends()['ggml'])['ggml-cuda:0']) ? 'ggml-cuda:0' : 'ggml-cpu:0')]);
$xv = Tensor::fromArray(array_map(fn($r) => array_map(fn($c) => (($r * 7 + $c) % 11 - 5) / 4, range(0, $k - 1)), range(0, 2)), DType::Float16);
$y = $p->compute($folded, ['x' => $xv])[0];
$plan = end($p->stats($folded)['plans']);
echo 'folded weights: ', $plan['folded'], ', operations: ', $plan['operations'], "\n";
$ref = (new Skein\Project(backend: 'reference'))->compute($folded, ['x' => $xv])[0];
$a = $y->convert(DType::Float32)->toArray(); $r = $ref->convert(DType::Float32)->toArray();
$err = 0.0;
foreach ($a as $i => $row) foreach ($row as $j => $v) $err = max($err, abs($v - $r[$i][$j]) / max(1.0, abs($r[$i][$j])));
var_dump($err < 1e-2);
?>
--EXPECT--
folded weights: 3, operations: 5
bool(true)
