--TEST--
ggml: Float32 products at matmul precision 'highest' on every ggml device (round 40). ggml-cuda's and ggml-vulkan's batched Float32 products round their inputs to 11 bits ('high'); at 'highest' the plugin splits each operand into a high and a low part and adds three products. Checked against the product in Float64: the error is within 2^-21 of sum |a b| (at 'high' it is about 2^-12, and within 2^-9: ggml-vulkan's batched products stage the inputs as Float16, so its 'high' and 'highest' products of more than 8 rows are computed 8 rows at a time by its Float32 matrix-vector kernels, and its 'medium' ones scale each row first so that an activation above 65504 is no inf; each device's class is measured, not taken from its name), for values of very different magnitudes, values above 2^100 (split scaled), a batch broadcast weight, an operand that is a view at an odd offset (ggml-vulkan asserted on its alignment: the gradient of inv()), and infinities and NaN, which come out as Float32's products give them
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Graph, Input, Project};
use Skein\{MatMul, Slice};

function t(array $shape, array $v): Tensor { return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); }
function flat(Tensor $t): array
{
    $t = $t->buffer->device->hostAccessible ? $t : $t->to(Buffers\CpuDevice::get());
    return array_values(unpack('g*', $t->buffer->toString()));
}
/* the rows of a [.., M, K] times b [.., K, N] in Float64 (b's batch broadcast), and sum |a b| per result */
function product(array $a, array $as, array $b, array $bs): array
{
    [$M, $K] = array_slice($as, -2); $N = end($bs);
    $batches = (int)array_product(array_slice($as, 0, -2)); $bb = (int)array_product(array_slice($bs, 0, -2));
    $r = $m = [];
    for ($z = 0; $z < $batches; $z++) for ($i = 0; $i < $M; $i++) for ($j = 0; $j < $N; $j++) {
        $s = 0.0; $q = 0.0;
        for ($k = 0; $k < $K; $k++) { $p = $a[($z * $M + $i) * $K + $k] * $b[(($bb > 1 ? $z : 0) * $K + $k) * $N + $j]; $s += $p; $q += abs($p); }
        $r[] = $s; $m[] = $q;
    }
    return [$r, $m];
}
function vals(int $n, float $spread, int $seed): array
{
    $v = [];
    for ($i = 0; $i < $n; $i++) { $x = sin($i * 1.37 + $seed) * 1.5; $v[] = $x * 2 ** (round(sin($i * 0.71 + $seed * 3) * $spread)); }
    return array_values(unpack('g*', pack('g*', ...$v)));   /* (as Float32) */
}

$cases = [
    'values of one magnitude' => [[3, 40, 64], vals(3 * 40 * 64, 0, 1), [64, 24], vals(64 * 24, 0, 2)],
    'magnitudes 2^-20 .. 2^20' => [[16, 128], vals(16 * 128, 20, 3), [128, 9], vals(128 * 9, 20, 4)],
    'values above 2^100' => [[8, 32], array_map(fn($x) => $x * 2 ** 110, vals(8 * 32, 0, 5)), [32, 8], array_map(fn($x) => $x * 2 ** -105, vals(32 * 8, 0, 6))],
    'a batch of weights broadcast' => [[4, 10, 33], vals(4 * 10 * 33, 4, 7), [1, 33, 12], vals(33 * 12, 4, 8)],
];
$bad = 0;
foreach (Skein\backends()['ggml'] as $d) {
    $pd = new Project(backend: 'ggml', options: ['device' => $d]);
    foreach ($cases as $name => [$as, $av, $bs, $bv]) {
        $a = new Input('a', DType::Float32, $as); $b = new Input('b', DType::Float32, $bs);
        $g = new Graph(['hi' => new MatMul($a, $b, Skein\Precision::Highest), 'lo' => new MatMul($a, $b, Skein\Precision::High)]);
        [$hi, $lo] = array_map('flat', $pd->compute($g, ['a' => t($as, $av), 'b' => t($bs, $bv)]));
        [$want, $mag] = product($av, $as, $bv, $bs);
        $eh = $el = 0.0;
        foreach ($want as $k => $w) { $eh = max($eh, abs($hi[$k] - $w) / $mag[$k]); $el = max($el, abs($lo[$k] - $w) / $mag[$k]); }
        if (!($eh <= 2 ** -21)) { $bad++; printf("%s, %s: 'highest' off by %.3g of sum |a b| ('high': %.3g)\n", $d, $name, $eh, $el); }
        if (!($el <= 2 ** -9)) { $bad++; printf("%s, %s: 'high' off by %.3g of sum |a b|\n", $d, $name, $el); }
    }
    /* (round 14) activations past Float16's range (1e5) and among its subnormals (1e-6): at every precision the result is finite and within the
     * precision's bound, on a device whose batched products stage the inputs as Float16 too (the plugin scales the rows first) */
    foreach ([1e5, 1e-6] as $scale) foreach (['medium' => 2 ** -8 + 2 ** -17, 'high' => 2 ** -9, 'highest' => 2 ** -21] as $prec => $bnd) {
        $as = [40, 64]; $bs = [64, 24];
        $av = array_map(fn($v) => $v * $scale, vals(40 * 64, 0, 13)); $bv = vals(64 * 24, 0, 14);
        $a = new Input('a', DType::Float32, $as); $b = new Input('b', DType::Float32, $bs);
        $got = flat($pd->compute(new Graph(['p' => new MatMul($a, $b, Skein\Precision::from($prec))]), ['a' => t($as, $av), 'b' => t($bs, $bv)])[0]);
        [$want, $mag] = product($av, $as, $bv, $bs);
        $worst = 0.0;
        foreach ($want as $k => $w) $worst = is_finite($got[$k]) ? max($worst, abs($got[$k] - $w) / ($mag[$k] * $bnd + 1e-37)) : INF;
        if (!($worst <= 1.0)) { $bad++; printf("%s, activations of %g at '%s': %s of the bound (inf or NaN: past Float16)\n", $d, $scale, $prec, is_finite($worst) ? sprintf('%.3g times', $worst) : 'not finite, beyond'); }
    }
    /* an operand that is a view at an odd offset (a slice of a row), and infinities and NaN */
    $x = new Input('x', DType::Float32, [5, 7]); $y = new Input('y', DType::Float32, [6, 4]);
    $v = new Slice($x, [[1, 5], [1, 7]]);   /* [4, 6], starting at element 8 */
    $g = new Graph(['p' => new MatMul($v, $y, Skein\Precision::Highest)]);
    $xv = vals(35, 3, 9); $yv = vals(24, 3, 10);
    $xv[8] = INF; $xv[16] = NAN; $yv[3] = 0.0; $yv[7] = 0.0;   /* row 0 of the view starts with inf (times 0 in column 3: NaN), row 1 has a NaN */
    $got = flat($pd->compute($g, ['x' => t([5, 7], $xv), 'y' => t([6, 4], $yv)])[0]);
    $sv = []; for ($i = 1; $i < 5; $i++) for ($k = 1; $k < 7; $k++) $sv[] = $xv[$i * 7 + $k];
    [$want, $mag] = product($sv, [4, 6], $yv, [6, 4]);
    foreach ($want as $k => $w) {
        $ok = is_nan($w) ? is_nan($got[$k]) : (is_infinite($w) ? $got[$k] === $w : abs($got[$k] - $w) <= 2 ** -21 * $mag[$k]);
        if (!$ok) { $bad++; printf("%s, a view with infinities and NaN: result %d is %s, want %s\n", $d, $k, var_export($got[$k], true), var_export($w, true)); }
    }
}
/* a captured BFloat16 weight cast to Float32 (a checkpoint's weight as a SkeinLang recipe's f32(w) gives it, which the plan folds into a Float32
 * weight) times a Float32 activation of 40 rows: a Float32 product, held to 'highest' (round 72: it was exempt as a product of a narrower
 * operand, and ggml-cuda's batched product rounded the activation to TF32) */
$wv = vals(48 * 64, 2, 11);
$wb = (new Project(backend: 'reference'))->compute(new Graph(['w' => new Skein\Cast(t([48, 64], $wv), DType::BFloat16)]), [])[0];
$wf = flat((new Project(backend: 'reference'))->compute(new Graph(['w' => new Skein\Cast($wb, DType::Float32)]), [])[0]);
$x = new Input('x', DType::Float32, [40, 64]);
$xv = vals(40 * 64, 3, 12);
$g = new Graph(['p' => new MatMul($x, new Skein\Permute(new Skein\Cast($wb, DType::Float32), [1, 0]), Skein\Precision::Highest)]);
$wt = []; for ($k = 0; $k < 64; $k++) for ($j = 0; $j < 48; $j++) $wt[] = $wf[$j * 64 + $k];
[$want, $mag] = product($xv, [40, 64], $wt, [64, 48]);
foreach (Skein\backends()['ggml'] as $d) {
    $got = flat((new Project(backend: 'ggml', options: ['device' => $d]))->compute($g, ['x' => t([40, 64], $xv)])[0]);
    $e = 0.0;
    foreach ($want as $k => $w) $e = max($e, abs($got[$k] - $w) / $mag[$k]);
    if (!($e <= 2 ** -21)) { $bad++; printf("%s, a BFloat16 weight cast to Float32: 'highest' off by %.3g of sum |a b|\n", $d, $e); }
}
echo $bad ? "$bad defects\n" : "every product within 2^-21 of sum |a b|, infinities and NaN as Float32's\n";
?>
--EXPECT--
every product within 2^-21 of sum |a b|, infinities and NaN as Float32's
