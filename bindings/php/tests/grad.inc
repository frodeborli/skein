<?php
/* grad(): the gradients against central finite differences, in Float64 on whatever backend computes. Each case: inputs (Tensors), a function of them
 * as Skein\Inputs returning one Expression or a list (non-float results are left out), and a tolerance; the loss is the sum of each float result
 * times a fixed random tensor. Every float input is differentiated; up to 12 of its elements are perturbed by h. */
use Buffers\{Buffer, DType, Tensor};
use Skein\Input;

function gfd_rand(array $shape, float $scale = 1.0, float $off = 0.0): Tensor
{
    $v = [];
    for ($i = 0, $n = array_product($shape); $i < $n; $i++) $v[] = $off + (mt_rand() / mt_getrandmax() - 0.5) * 2 * $scale;
    return Buffer::fromString(pack('e*', ...$v))->view(DType::Float64, $shape);
}

function gfd_ints(array $shape, array $v, DType $dt = DType::Int64): Tensor
{
    return Skein\cast(Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, $shape), $dt)->compute();
}

function gfd_flat($t): array
{
    return array_values(unpack('e*', Skein\contiguous(Skein\cast($t, DType::Float64))->compute()->buffer->toString()));
}

function gfd_isfloat(?DType $d): bool
{
    return in_array($d, [DType::Float64, DType::Float32, DType::Float16, DType::BFloat16], true);
}

/** compute() with the inputs it takes of $vals (a gradient may not depend on all of them; extra bindings are errors) */
function gfd_compute(Skein\Expression $e, array $vals): Tensor
{
    for (;;) {
        try {
            return $e->compute($vals);
        } catch (ValueError $x) {
            if (!preg_match("/^Unknown input '(.*)'$/", $x->getMessage(), $m)) throw $x;
            unset($vals[$m[1]]);
        }
    }
}

/** "name: ok" or the worst element; $h the step, $tol relative to the largest gradient magnitude of the input (at least 1) */
function gfd_check(string $name, array $vals, callable $f, float $tol = 1e-6, float $h = 1e-5): string
{
    $ins = [];
    foreach ($vals as $k => $t) $ins[$k] = new Input($k, $t->dtype, $t->shape->toArray());
    $outs = $f($ins);
    if (!is_array($outs)) $outs = [$outs];
    $loss = null;
    foreach ($outs as $o) {
        if (!gfd_isfloat($o->dtype)) continue;
        $r = gfd_rand(gfd_compute($o, $vals)->shape->toArray());
        $term = Skein\sum(Skein\mul(Skein\cast($o, DType::Float64), $r));
        $loss = $loss === null ? $term : $loss + $term;
    }
    $wrt = [];
    foreach ($ins as $k => $in) if (gfd_isfloat($in->dtype)) $wrt[$k] = $in;
    $gs = Skein\grad($loss, $wrt);
    $worst = 0.0; $at = '';
    foreach ($wrt as $k => $in) {
        if ($gs[$k]->dtype !== $vals[$k]->dtype) return "$name: the gradient of $k is {$gs[$k]->dtype->name}";
        $g = gfd_flat(gfd_compute($gs[$k], $vals));
        $x = gfd_flat($vals[$k]);
        $n = count($x);
        $scale = max(1.0, max(array_map('abs', $g)));
        $pick = $n <= 12 ? range(0, $n - 1) : array_map(fn($j) => (int)($j * ($n - 1) / 11), range(0, 11));
        foreach ($pick as $e) {
            $v = $vals;
            $y = [];
            foreach ([1, -1] as $s) {
                $xp = $x; $xp[$e] += $s * $h;
                $v[$k] = Skein\cast(Buffer::fromString(pack('e*', ...$xp))->view(DType::Float64, $vals[$k]->shape->toArray()), $vals[$k]->dtype)->compute();
                $y[] = gfd_flat(gfd_compute($loss, $v))[0];
            }
            $d = abs(($y[0] - $y[1]) / (2 * $h) - $g[$e]) / $scale;
            if ($d > $worst) { $worst = $d; $at = sprintf("%s[%d]: grad %.9g, finite difference %.9g", $k, $e, $g[$e], ($y[0] - $y[1]) / (2 * $h)); }
        }
    }
    return $worst <= $tol ? "$name: ok" : sprintf("%s: %.3g > %.3g at %s", $name, $worst, $tol, $at);
}
