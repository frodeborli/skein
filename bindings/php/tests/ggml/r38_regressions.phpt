--TEST--
ggml: the defects the differential op tests (tools/diffops) found in round 38, on every ggml device against the reference backend: scatter_add() and take() with negative indices (the gradient of take() was silently wrong), indices of more than one axis, zero-size inputs and results, a product over K = 0 and products of vectors (ggml-cpu aborted), Int32 to Float16 (ggml-cpu aborted), values of more than 4 dimensions (elementwise with broadcasting, permute, sums, slices, flips; were refused, then a result was allocated too small), floating-point arange (rounded once, as the reference), a batch-broadcast product's gradient on ggml-vulkan; equal() of NaN, pad() of more than 4 dimensions and with -inf, an outer product's gradient on ggml-cuda (round 38, part 2: the compositions of skein-std)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Graph, Input, Project};
use Skein\{Add, Arange, Cast, Div, Equal, Flip, Less, MatMul, Mul, Neg, Pad, Permute, Reshape, ScatterAdd, Slice, Sum, Take};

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
$x6 = t([2, 3, 1, 2, 3, 2], seq([2, 3, 1, 2, 3, 2]));
$cases = [
    'scatter_add, negative and repeated indices' => [['x' => t([5, 3], seq([5, 3])), 'i' => t([7], [-1, 0, -5, 4, 0, -2, 2], DType::Int64), 'u' => t([7, 3], seq([7, 3], 0.5))],
        fn($I) => [new ScatterAdd($I['x'], $I['i'], $I['u'], 0)], 1e-6],
    'take, negative indices of an input (its rows read in place)' => [['x' => t([6, 4], seq([6, 4])), 'i' => t([3], [-1, 2, -6], DType::Int64)],
        fn($I) => [new Take($I['x'], $I['i'], 0)], 0],
    'the gradient of take along the last axis, negative indices' => [['x' => t([3, 4, 5], seq([3, 4, 5])), 'i' => t([6], [-1, 0, -5, 4, 0, -2], DType::Int64)],
        fn($I) => Skein\grad(new Sum(new Mul(new Take($I['x'], $I['i'], -1), new Take($I['x'], $I['i'], -1))), [$I['x']]), 1e-6],
    'the gradient of take with indices of two axes' => [['x' => t([6, 4], seq([6, 4])), 'i' => t([2, 3], [5, 0, 5, 1, 2, 3], DType::Int64)],
        fn($I) => Skein\grad(new Sum(new Mul(new Take($I['x'], $I['i'], 0), new Take($I['x'], $I['i'], 0))), [$I['x']]), 1e-6],
    'zero-size input and result' => [['x' => t([0, 3], [])], fn($I) => [new Neg($I['x']), new Sum($I['x'], 0)], 0],
    'a zero-size input padded in front (round 46: ggml-metal pads at the end and rolls forward, and ggml_roll aborted on a dimension of 0, for every device of the plugin)' =>
        [['x' => t([0, 4], [])], fn($I) => [new Pad($I['x'], [[0, 0], [2, 1]]), new Pad($I['x'], [[1, 0], [0, 0]], 3.0)], 0],
    'a product over K = 0, and its gradients (zero-size)' => [['a' => t([3, 0], []), 'b' => t([0, 2], [])],
        fn($I) => [new MatMul($I['a'], $I['b']), ...Skein\grad(new Sum(new MatMul($I['a'], $I['b'])), [$I['a'], $I['b']])], 0],
    'products of vectors, and their gradients' => [['v' => t([4], seq([4])), 'm' => t([4, 5], seq([4, 5])), 'n' => t([3, 4], seq([3, 4]))],
        fn($I) => [new MatMul($I['v'], $I['m']), new MatMul($I['n'], $I['v']), ...Skein\grad(new Sum(new MatMul($I['v'], $I['m'])), [$I['v'], $I['m']])], 2e-3],
    'Int32 to Float16' => [['x' => t([3, 5], [-9, -3, 0, 1, 2, 7, 9, 100, -100, 2047, 2049, -2049, 4, 5, 6], DType::Int32)], fn($I) => [new Cast($I['x'], DType::Float16)], 0],
    'six dimensions: broadcasting operands, permute, sum with keepdims, slices, flip' => [['x' => $x6, 'y' => t([1, 3, 5, 1, 3, 1], seq([1, 3, 5, 1, 3, 1], 0.9))],
        fn($I) => [new Add(new Slice($I['x'], [[0, 2], [0, 3], [0, 1], [0, 1]]), $I['y']), new Permute($I['x'], [5, 3, 1, 0, 4, 2]), new Sum($I['x'], [1, 3, 5], true),
            new Slice($I['x'], [[1, 2], [null, null, -2], [0, 1], [0, 2], [2, 0, -1]]), new Flip($I['x'], [0, 4]),
            ...Skein\grad(new Sum(new Mul(new Add(new Slice($I['x'], [[0, 2], [0, 3], [0, 1], [0, 1]]), $I['y']), 3.0)), [$I['x'], $I['y']])], 1e-6],
    'floating-point arange (rounded once from Float64) and an empty one' => [[], fn($I) => [new Arange(0.1, 2.0, 0.3, DType::Float32), new Arange(0.1, 7.3, 0.7, DType::Float16), new Arange(3.0, 3.0, 1.0, DType::Float32)], 0],
    'equal() of NaN (was true: 1 - step(|NaN|)) and of infinities, less() of NaN' => [['a' => t([6], [0, 1, -1, 0, 2, 3]), 'b' => t([6], [0, 0, 0, 1, 0, 3])],
        fn($I) => [new Equal(new Div($I['a'], $I['b']), new Div($I['a'], $I['b'])), new Equal(new Div($I['a'], $I['b']), INF), new Less(new Div($I['a'], $I['b']), 1.0)], 0],
    'pad of six dimensions along the inner axes (was refused), pad with -inf (was NaN: -inf times the zeros of the inside)' => [['x' => $x6, 'm' => t([3, 4], seq([3, 4]))],
        fn($I) => [new Pad($I['x'], [[0, 0], [0, 0], [0, 0], [1, 2], [0, 1], [2, 0]], 0.5), new Pad($I['m'], [[1, 0], [0, 2]], -INF),
            ...Skein\grad(new Sum(new Mul(new Pad($I['x'], [[0, 0], [0, 0], [0, 0], [0, 0], [0, 0], [1, 1]], 0), 2.0)), [$I['x']])], 0],
    'the gradient of an outer product (an operand of one row with a row stride of 0: cuBLAS refused, the process aborted)' => [['u' => t([1, 3, 1], seq([3])), 'v' => t([1, 1, 4], seq([4], 0.7))],
        fn($I) => Skein\grad(new Sum(new Mul(new MatMul($I['u'], $I['v']), new Reshape(new Arange(1.0, 13.0, 1.0, DType::Float32), [1, 3, 4]))), [$I['u'], $I['v']]), 2e-3],
    'the gradient of a batch-broadcast product' => [['a' => t([2, 1, 3, 4], seq([2, 1, 3, 4])), 'b' => t([3, 4, 2], seq([3, 4, 2]))],
        fn($I) => Skein\grad(new Sum(new MatMul($I['a'], $I['b'])), [$I['a'], $I['b']]), 2e-3],
];
$bad = 0;
foreach ($cases as $name => [$in, $fn, $tol]) {
    $I = [];
    foreach ($in as $k => $v) $I[$k] = new Input($k, $v->dtype, $v->shape->toArray());
    $outs = $fn($I);
    $g = new Graph(array_combine(array_map(fn($k) => "o$k", array_keys($outs)), array_values($outs)));
    $vals = array_intersect_key($in, $g->inputs);
    $want = array_map('flat', (new Project(backend: 'reference'))->compute($g, $vals));
    foreach (Skein\backends()['ggml'] as $d) {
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
