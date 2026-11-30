--TEST--
Conv2d and GroupNorm (named operations): the reference backend against sums written out in PHP (strides, padding, dilation, groups, odd sizes), a symbolic batch, the gradients, and the errors
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Conv2d, Graph, GroupNorm, Input, Sum};

mt_srand(5);
function rnd(array $s) { return Buffer::fromString(pack('g*', ...array_map(fn() => mt_rand() / mt_getrandmax() - 0.5, range(1, array_product($s)))))->view(DType::Float32, $s); }
function conv_php(array $x, array $w, ?array $b, int $sh, int $sw, int $ph, int $pw, int $dh, int $dw, int $groups): array
{
    [$N, $C, $H, $W, $O, $CG, $KH, $KW] = [count($x), count($x[0]), count($x[0][0]), count($x[0][0][0]), count($w), count($w[0]), count($w[0][0]), count($w[0][0][0])];
    $Ho = intdiv($H + 2 * $ph - $dh * ($KH - 1) - 1, $sh) + 1; $Wo = intdiv($W + 2 * $pw - $dw * ($KW - 1) - 1, $sw) + 1;
    $y = [];
    for ($n = 0; $n < $N; $n++) for ($o = 0; $o < $O; $o++) for ($a = 0; $a < $Ho; $a++) for ($c0 = 0; $c0 < $Wo; $c0++) {
        $acc = $b[$o] ?? 0.0;
        $base = intdiv($o, intdiv($O, $groups)) * $CG;
        for ($c = 0; $c < $CG; $c++) for ($i = 0; $i < $KH; $i++) for ($j = 0; $j < $KW; $j++) {
            [$ih, $iw] = [$a * $sh - $ph + $i * $dh, $c0 * $sw - $pw + $j * $dw];
            if ($ih >= 0 && $ih < $H && $iw >= 0 && $iw < $W) $acc += $x[$n][$base + $c][$ih][$iw] * $w[$o][$c][$i][$j];
        }
        $y[$n][$o][$a][$c0] = $acc;
    }
    return $y;
}
function flat(array $a): array { $o = []; array_walk_recursive($a, function ($v) use (&$o) { $o[] = $v; }); return $o; }
$R = new Skein\Project(backend: 'reference');   // (the reference backend's, as the test says: under the default project's GPU the sums are a device's)
function near(array $a, array $b, float $tol): bool { $a = flat($a); $b = flat($b); if (count($a) !== count($b)) return false; foreach ($a as $i => $v) if (abs($v - $b[$i]) > $tol) return false; return true; }

$cases = [   // x, w, bias, stride, padding, dilation, groups
    [[2, 3, 5, 6], [4, 3, 3, 3], true, 1, 1, 1, 1],
    [[1, 4, 7, 5], [6, 2, 3, 2], true, [2, 1], [1, 2], [1, 2], 2],
    [[1, 6, 5, 5], [6, 1, 3, 3], false, 2, 1, 1, 6],
    [[3, 2, 4, 4], [5, 2, 1, 1], true, 1, 0, 1, 1],
    [[1, 2, 9, 8], [3, 2, 3, 3], true, 3, 0, 1, 1],
    [[1, 1, 3, 3], [2, 1, 5, 5], true, 1, 1, 1, 1],
];
foreach ($cases as $k => [$xs, $ws, $bias, $st, $pad, $dil, $groups]) {
    [$x, $w, $b] = [rnd($xs), rnd($ws), $bias ? rnd([$ws[0]]) : null];
    $y = new Conv2d($x, $w, $b, $st, $pad, $dil, $groups);
    [$sh, $sw] = is_array($st) ? $st : [$st, $st]; [$ph, $pw] = is_array($pad) ? $pad : [$pad, $pad]; [$dh, $dw] = is_array($dil) ? $dil : [$dil, $dil];
    $want = conv_php($x->toArray(), $w->toArray(), $b?->toArray(), $sh, $sw, $ph, $pw, $dh, $dw, $groups);
    $got = $R->compute($y);
    echo "conv2d $k: [", implode(', ', $got->shape->toArray()), '] ', near($got->toArray(), $want, 2e-6) ? 'ok' : 'DIFFERS', "\n";
}
/* a symbolic batch: one graph, two batch sizes */
$xi = new Input('x', DType::Float32, ['batch', 3, 5, 6]);
[$w, $b] = [rnd([4, 3, 3, 3]), rnd([4])];
$g = new Graph(['y' => new Conv2d($xi, $w, $b, 2, 1), 'n' => new GroupNorm($xi, 3, rnd([3]), rnd([3]))]);
foreach ([1, 3] as $n) {
    $x = rnd([$n, 3, 5, 6]);
    [$y] = $R->compute($g, ['x' => $x]);
    echo "batch $n: [", implode(', ', $y->shape->toArray()), '] ', near($y->toArray(), conv_php($x->toArray(), $w->toArray(), $b->toArray(), 2, 2, 1, 1, 1, 1, 1), 2e-6) ? 'ok' : 'DIFFERS', "\n";
}
/* group_norm against the sums in PHP (doubles) */
foreach ([[[2, 6, 3, 4], 3, true, 1e-5], [[1, 4, 5], 4, true, 1e-6], [[3, 8], 2, false, 1e-5], [[1, 6, 2, 2], 1, true, 1e-5]] as $k => [$xs, $groups, $aff, $eps]) {
    [$x, $w, $b] = [rnd($xs), $aff ? rnd([$xs[1]]) : null, $aff ? rnd([$xs[1]]) : null];
    $got = $R->compute(new GroupNorm($x, $groups, $w, $b, $eps));
    $v = flat($x->toArray());
    [$N, $C] = $xs; $S = intdiv(count($v), $N * $C); $cg = intdiv($C, $groups); $L = $cg * $S;
    $want = [];
    for ($n = 0; $n < $N; $n++) for ($q = 0; $q < $groups; $q++) {
        $span = array_slice($v, ($n * $groups + $q) * $L, $L);
        $m = array_sum($span) / $L; $var = array_sum(array_map(fn($e) => ($e - $m) ** 2, $span)) / $L;
        foreach ($span as $i => $e) { $c = $q * $cg + intdiv($i, $S); $want[] = ($e - $m) / sqrt($var + $eps) * ($w ? $w->toArray()[$c] : 1.0) + ($b ? $b->toArray()[$c] : 0.0); }
    }
    echo "group_norm $k: ", near($got->toArray(), $want, 5e-6) ? 'ok' : 'DIFFERS', "\n";
}
/* gradients: through the decompositions; d sum(conv) / d bias = the positions per channel */
[$x, $w, $b] = [rnd([2, 3, 5, 6]), new Skein\Parameter(rnd([4, 3, 3, 3])), new Skein\Parameter(rnd([4]))];
[$gb, $gw] = Skein\grad(new Sum(new Conv2d($x, $w, $b, 1, 1)), [$b, $w]);
echo 'd/d bias: ', json_encode($R->compute($gb)->toArray()), ', d/d weight: [', implode(', ', $R->compute($gw)->shape->toArray()), "]\n";
[$gx] = Skein\grad(new Sum(new GroupNorm($xp = new Skein\Parameter(rnd([1, 4, 3, 3])), 4, rnd([4]), rnd([4]))), [$xp]);
echo 'd/d x of sum(group_norm): largest ', max(array_map('abs', flat($R->compute($gx)->toArray()))) < 1e-3 ? 'about 0 (a group per channel: the sum of a normalised group does not depend on x)' : 'NOT 0', "\n";
/* the errors */
$try = function (string $what, callable $f) { try { $f(); echo "$what: no error\n"; } catch (Throwable $e) { echo "$what: ", get_class($e), ': ', $e->getMessage(), "\n"; } };
$x = rnd([1, 4, 5, 5]);
$try('channels', fn() => new Conv2d($x, rnd([2, 3, 3, 3])));
$try('groups', fn() => new Conv2d($x, rnd([2, 4, 3, 3]), null, 1, 0, 1, 3));
$try('weight per group', fn() => new Conv2d($x, rnd([4, 4, 3, 3]), null, 1, 0, 1, 2));
$try('kernel too large', fn() => new Conv2d($x, rnd([2, 4, 7, 3]), null, 1, 0));
$try('dilated kernel too large', fn() => new Conv2d($x, rnd([2, 4, 3, 3]), null, 1, 0, 3));
$try('stride 0', fn() => new Conv2d($x, rnd([2, 4, 3, 3]), null, 0));
$try('negative padding', fn() => new Conv2d($x, rnd([2, 4, 3, 3]), null, 1, -1));
$try('stride of three', fn() => new Conv2d($x, rnd([2, 4, 3, 3]), null, [1, 1, 1]));
$try('bias size', fn() => new Conv2d($x, rnd([2, 4, 3, 3]), rnd([3])));
$try('rank', fn() => new Conv2d(rnd([4, 5, 5]), rnd([2, 4, 3, 3])));
$try('integers', fn() => new Conv2d(new Skein\Cast($x, DType::Int32), rnd([2, 4, 3, 3])));
$try('group_norm groups', fn() => new GroupNorm($x, 3));
$try('group_norm 0 groups', fn() => new GroupNorm($x, 0));
$try('group_norm weight size', fn() => new GroupNorm($x, 2, rnd([5])));
$try('group_norm bias without weight', fn() => new GroupNorm($x, 2, null, rnd([4])));
$try('group_norm rank', fn() => new GroupNorm(rnd([4]), 2));
?>
--EXPECT--
conv2d 0: [2, 4, 5, 6] ok
conv2d 1: [1, 6, 4, 7] ok
conv2d 2: [1, 6, 3, 3] ok
conv2d 3: [3, 5, 4, 4] ok
conv2d 4: [1, 3, 3, 2] ok
conv2d 5: [1, 2, 1, 1] ok
batch 1: [1, 4, 3, 3] ok
batch 3: [3, 4, 3, 3] ok
group_norm 0: ok
group_norm 1: ok
group_norm 2: ok
group_norm 3: ok
d/d bias: [60,60,60,60], d/d weight: [4, 3, 3, 3]
d/d x of sum(group_norm): largest about 0 (a group per channel: the sum of a normalised group does not depend on x)
channels: ValueError: conv2d(): the weight has 3 input channels per group, x 4 in 1 groups
groups: ValueError: conv2d(): 4 input channels do not divide into 3 groups
weight per group: ValueError: conv2d(): the weight has 4 input channels per group, x 4 in 2 groups
kernel too large: ValueError: conv2d(): the kernel (7 with dilation 1) is larger than the padded input (5)
dilated kernel too large: ValueError: conv2d(): the kernel (3 with dilation 3) is larger than the padded input (5)
stride 0: ValueError: conv2d(): the strides (0, 0) must be positive
negative padding: ValueError: conv2d(): the padding (-1, -1) must not be negative
stride of three: TypeError: Skein\Conv2d::__construct(): Argument #4 ($stride) must be of type int or a list of two ints ([height, width])
bias size: ValueError: conv2d(): the bias has 3 values, the weight 2 output channels
rank: ValueError: conv2d(): x must have 4 dimensions, not 3
integers: TypeError: conv2d(): x must be of a floating point dtype, not Int32
group_norm groups: ValueError: group_norm(): 4 channels do not divide into 3 groups
group_norm 0 groups: ValueError: group_norm(): groups 0 must be positive
group_norm weight size: ValueError: group_norm(): the weight has 5 values, x 4 channels
group_norm bias without weight: ValueError: Skein\GroupNorm::__construct(): Argument #4 ($bias) needs a weight (pass ones for none)
group_norm rank: ValueError: group_norm(): x needs a channel axis ([N, C, ...]), it has 1 dimensions
