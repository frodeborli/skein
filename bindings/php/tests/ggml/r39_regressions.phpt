--TEST--
ggml: defects that round 39's cases (linear algebra in skein-std, ONNX MaxPool indices) found, on every ggml device against the reference backend: a broadcast (REPEAT) of a strided view aborted ggml-cpu (the gradient of an upper Cholesky factor), a broadcast of an Int32 value of more than 4 dimensions was refused by ggml-cuda (MaxPool's indices), a product of a batch of zero matrices divided by zero (the linear algebra's cases of an empty batch)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Graph, Input, Project};
use Skein\{Arange, Less, MatMul, Reshape, Sum, Where};
use Skein\linalg\{Cholesky, Eye, MatrixTranspose};
require getenv('SKEIN_STD') ? getenv('SKEIN_STD') . '/vendor/autoload.php' : __DIR__ . '/../../skein-std/vendor/autoload.php';

function t(array $shape, array $v, DType $dt = DType::Float32): Tensor
{
    $n = (int)array_product($shape);
    return $n ? Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, [$n])->convert($dt)->buffer->view($dt, $shape) : Buffer::fromString('')->view($dt, $shape);
}
function seq(array $shape, float $scale = 0.37): array { $n = (int)array_product($shape); $v = []; for ($i = 0; $i < $n; $i++) $v[] = round(sin($i * 1.7 + 0.3) * 2, 3) * $scale; return $v; }
function flat(Tensor $t): array
{
    $t = $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    return array_product($t->shape->toArray()) ? array_values(unpack('e*', $t->convert(DType::Float64)->buffer->toString())) : [];
}

/* name => [inputs, fn(Inputs): list of results, tolerance (relative to the largest magnitude)] */
$cases = [
    'the gradient of a transposed (strided) value broadcast: an upper Cholesky factor' => [['x' => t([2, 4, 4], seq([2, 4, 4]))],
        fn($I) => Skein\grad(new Sum(new Cholesky(new MatMul($I['x'], new MatrixTranspose($I['x']), Skein\Precision::Highest) + new Eye(4) * 4, true) * new Arange(1.0, 5.0, 1.0, DType::Float32)), [$I['x']]), 1e-4],
    'an Int32 value of 5 dimensions broadcast in an elementwise operation' => [['x' => t([2, 3, 4, 1, 2], seq([2, 3, 4, 1, 2]))],
        fn($I) => [new Where(new Less($I['x'], 0.1), new Reshape(new Arange(0, 4, 1, DType::Int32), [1, 1, 4, 1, 1]), -1)], 0],
    'products of a batch of zero matrices (one broadcast)' => [['a' => t([0, 3, 3], []), 'b' => t([1, 3, 2], seq([1, 3, 2]))],
        fn($I) => [new MatMul($I['a'], $I['a']), new MatMul($I['a'], $I['b'])], 0],
];
/* (the linear algebra multiplies at matmul precision 'highest', which only ggml-cpu has: the first case runs there alone) */
$only = ['the gradient of a transposed (strided) value broadcast: an upper Cholesky factor' => 'ggml-cpu'];
$bad = 0;
foreach ($cases as $name => [$in, $fn, $tol]) {
    $I = [];
    foreach ($in as $k => $v) $I[$k] = new Input($k, $v->dtype, $v->shape->toArray());
    $outs = $fn($I);
    $g = new Graph(array_combine(array_map(fn($k) => "o$k", array_keys($outs)), array_values($outs)));
    $vals = array_intersect_key($in, $g->inputs);
    $want = array_map('flat', (new Project(backend: 'reference'))->compute($g, $vals));
    foreach (Skein\backends()['ggml'] as $d) {
        if (isset($only[$name]) && !str_starts_with($d, $only[$name])) continue;
        try {
            $gp = new Project(backend: 'ggml', options: ['device' => $d], prefer: 'accuracy', matmulPrecision: 'high');
            $got = array_map('flat', $gp->compute($g, $vals));
            foreach ($gp->stats($g)['plans'] as $p) if (!str_starts_with((string)$p['backend'], 'ggml')) throw new Exception("ran on $p[backend]");
        } catch (Throwable $e) { $bad++; echo "$name on $d: ", get_class($e), ': ', $e->getMessage(), "\n"; continue; }
        foreach ($want as $k => $w) {
            $fin = array_filter($w, 'is_finite');
            $m = $fin ? max(array_map('abs', $fin)) : 0;
            $diff = count($got[$k]) === count($w) ? 0.0 : INF;
            foreach ($w as $j => $v) $diff = max($diff, $v === ($got[$k][$j] ?? NAN) ? 0.0 : abs($v - ($got[$k][$j] ?? NAN)));   /* (equal infinities) */
            if (!($diff <= $tol * $m)) { $bad++; printf("%s on %s: result %d differs by %.3g\n", $name, $d, $k, $diff); }
        }
    }
}
echo $bad ? "$bad defects\n" : "every case as the reference\n";
?>
--EXPECT--
every case as the reference
