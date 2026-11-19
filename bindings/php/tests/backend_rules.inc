<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * The arithmetic and input rules every backend follows (docs/design/semantics.md), checked on one Project: run_rules($project, $f64) prints one line
 * per rule, "ok" or what differs from PHP's own arithmetic (the oracle). $f64: the backend computes in Float64 (ggml holds Float64 as Float32).
 * Used by backend_rules.phpt (the reference), ggml/backend_rules.phpt (every ggml device) and pjrt/backend_rules.phpt.
 */
use Buffers\{Buffer, CpuDevice, DType, Tensor};
use Skein\{Cast, Concat, Fmod, Full, Graph, Input, Remainder};

function rules_compute(Skein\Project $p, Skein\Expression $e, array $in): array
{
    return $p->compute(new Graph(['y' => $e]), $in)[0]->to(CpuDevice::get())->toArray();
}

/* PHP's (int) of $v, then wrapped to $dt's width */
function rules_int(float $v, DType $dt): int
{
    $i = @(int)$v;
    $b = $dt->byteSize() * 8;
    if ($b < 64) {
        $i &= (1 << $b) - 1;
        if (str_starts_with($dt->name, 'Int') && $i >= 1 << ($b - 1)) $i -= 1 << $b;
    }
    return $i;
}

function rules_line(string $what, $got, $want): void
{
    echo $what, ': ', $got === $want ? 'ok' : json_encode($got) . ', PHP gives ' . json_encode($want), "\n";
}

function run_rules(Skein\Project $p, bool $f64 = true, bool $wide_ints = true): void
{
    $prev = error_reporting(E_ALL & ~E_WARNING);   /* (PHP 8.5 warns on (int) of NaN, INF and out-of-range floats: the oracle's own) */
    // Cast float -> int: PHP's (int): truncated, NaN and infinities 0, wrapped modulo 2^64, then to the dtype's width
    $vals = [NAN, INF, -INF, 3.9, -3.9, 300.7, -129.5, 70000.5, -2147483648.0, 2147483648.0, 4294967296.0 * 3 + 256.0, 1e20, -1e20];
    $srcs = $f64 ? [DType::Float64, DType::Float32] : [DType::Float32];
    foreach ($srcs as $src) {
        $xv = Tensor::fromArray($vals, $src);
        $exact = $xv->toArray();   /* (the values as the source dtype holds them) */
        $x = new Input('x', $src, [count($vals)]);
        foreach ([DType::Int32, DType::Int16, DType::UInt16, DType::Int8, DType::UInt8] as $dt)
            rules_line("cast {$src->name} to {$dt->name}", rules_compute($p, new Cast($x, $dt), ['x' => $xv]), array_map(fn($v) => rules_int($v, $dt), $exact));
        if ($wide_ints) rules_line("cast {$src->name} to Int64", rules_compute($p, new Cast($x, DType::Int64), ['x' => $xv]), array_map(fn($v) => rules_int($v, DType::Int64), $exact));
    }
    // Int -> Float32: rounded once (2^24 + 1 is a tie: to even; 2^24 + 3 rounds up)
    $ints = $wide_ints ? [16777217, 16777219, -16777219, (1 << 62) + (1 << 39) + 1, PHP_INT_MAX] : [16777217, 16777219, -16777219, 2147483647];
    $xi = new Input('i', $wide_ints ? DType::Int64 : DType::Int32, [count($ints)]);
    rules_line('cast to Float32 rounds once', rules_compute($p, new Cast($xi, DType::Float32), ['i' => Tensor::fromArray($ints, $wide_ints ? DType::Int64 : DType::Int32)]),
        Tensor::fromArray(array_map(fn($i) => (float)$i, $ints), DType::Float32)->toArray());
    if ($wide_ints) {   /* (and to BFloat16: (1 << 62) + (1 << 54) + 1 is above the tie, so up; through a Float32 it would be the tie, to even: down) */
        $xb = new Input('i', DType::Int64, [2]);
        rules_line('cast Int64 to BFloat16 rounds once', rules_compute($p, new Cast($xb, DType::BFloat16), ['i' => Tensor::fromArray([(1 << 62) + (1 << 54) + 1, -((1 << 62) + (1 << 54) + 1)], DType::Int64)]),
            [4.647714815446352e+18, -4.647714815446352e+18]);
    }
    if ($f64) {   /* Float64 -> BFloat16 rounded once, ties to even: values where the nearest Float32 is a BFloat16 tie (rounding twice: the wrong side) */
        $tv = [1 + 2 ** -8 + 2 ** -30, 1 + 3 * 2 ** -8 - 2 ** -30, -(1 + 2 ** -8 + 2 ** -30), -(1 + 3 * 2 ** -8 - 2 ** -30), 1 + 2 ** -8, 1 + 3 * 2 ** -8];
        $xd = new Input('d', DType::Float64, [count($tv)]);
        rules_line('cast Float64 to BFloat16 rounds once', rules_compute($p, new Cast($xd, DType::BFloat16), ['d' => Tensor::fromArray($tv, DType::Float64)]),
            [1.0078125, 1.0078125, -1.0078125, -1.0078125, 1.0, 1.015625]);
    }
    /* max and min of rows that are all -inf, +inf or -FLT_MAX, beside other rows (regression: ggml-cuda's argmax gave index -1 for such a row,
     * and max/min read another row's value) */
    $xr = new Input('xr', DType::Float32, [4, 2]);
    $rows = [[-INF, -INF], [1.5, -2.25], [INF, INF], [-3.4028234663852886e38, -3.4028234663852886e38]];
    rules_line('max and min of rows of infinities', rules_compute($p, new Concat([new Skein\Max($xr, 1), -new Skein\Max(-$xr, 1)], 0), ['xr' => Tensor::fromArray($rows, DType::Float32)]),
        [-INF, 1.5, INF, -3.4028234663852886e38, -INF, -2.25, INF, -3.4028234663852886e38]);
    /* a constant (full(), a weak scalar) of Float16 or BFloat16 rounded once from the double, not through the nearest Float32 (regression: ggml rounded twice) */
    $hb = new Input('hb', DType::BFloat16, [2]);
    $hh = new Input('hh', DType::Float16, [2]);
    rules_line('a BFloat16 and a Float16 constant round once', rules_compute($p, new Concat([new Cast(new Full([2], 1 + 2 ** -8 + 2 ** -30, DType::BFloat16), DType::Float32),
        new Cast($hb + (1 + 2 ** -8 + 2 ** -30), DType::Float32), new Cast(new Full([2], 1 + 2 ** -11 + 2 ** -40, DType::Float16), DType::Float32),
        new Cast($hh + (1 + 2 ** -11 + 2 ** -40), DType::Float32)], 0), ['hb' => Tensor::fromArray([0, 0], DType::BFloat16), 'hh' => Tensor::fromArray([0, 0], DType::Float16)]),
        [1.0078125, 1.0078125, 1.0078125, 1.0078125, 1 + 2 ** -10, 1 + 2 ** -10, 1 + 2 ** -10, 1 + 2 ** -10]);
    // % is Fmod (truncated: the dividend's sign, PHP's fmod and %); Remainder is the floor remainder (the divisor's sign)
    $a = [7.5, -7.5, 7.5, -7.5, 0.0, 5.0]; $b = [2.0, 2.0, -2.0, -2.0, 3.0, INF];
    $fa = new Input('a', DType::Float32, [6]); $fb = new Input('b', DType::Float32, [6]);
    $in = ['a' => Tensor::fromArray($a, DType::Float32), 'b' => Tensor::fromArray($b, DType::Float32)];
    rules_line('float %', rules_compute($p, $fa % $fb, $in), array_map(fn($x, $y) => fmod($x, $y), $a, $b));
    rules_line('float Remainder', rules_compute($p, new Remainder($fa, $fb), $in), array_map(fn($x, $y) => is_infinite($y) ? ($x == 0 || ($x > 0) === ($y > 0) ? $x : $y) : $x - $y * floor($x / $y), $a, $b));
    /* (not wide: ggml computes integers in Float32 and takes an input within 2^22, an error past it, round 73) */
    $ia = [7, -7, 7, -7, 0, $wide_ints ? PHP_INT_MIN >> 33 : -(1 << 22)]; $ib = [2, 2, -2, -2, 3, -1];
    $na = new Input('a', DType::Int32, [6]); $nb = new Input('b', DType::Int32, [6]);
    $in = ['a' => Tensor::fromArray($ia, DType::Int32), 'b' => Tensor::fromArray($ib, DType::Int32)];
    rules_line('int %', rules_compute($p, $na % $nb, $in), array_map(fn($x, $y) => $x % $y, $ia, $ib));
    rules_line('int Remainder', rules_compute($p, new Remainder($na, $nb), $in), array_map(function ($x, $y) { $r = $x % $y; return $r !== 0 && ($r < 0) !== ($y < 0) ? $r + $y : $r; }, $ia, $ib));
    if (!$wide_ints) {
        try { rules_compute($p, $na % $nb, ['a' => Tensor::fromArray([7, PHP_INT_MIN >> 33, 0, 0, 0, 0], DType::Int32), 'b' => $in['b']]); echo "int % past 2^22: no error\n"; }
        catch (Throwable $e) { echo 'int % past 2^22: ', get_class($e), str_contains($e->getMessage(), 'past 2^22') ? ', past 2^22' : ': ' . $e->getMessage(), "\n"; }
    }
    // integer errors after compute, with ext-buffers' class and wording
    foreach (['% 0' => fn($x) => $x % new Cast(new Input('z', DType::Int32, [6]), DType::Int32), '** -1' => fn($x) => $x ** (new Cast(new Input('z', DType::Int32, [6]), DType::Int32) - 1), '<< -1' => fn($x) => $x << new Cast(new Input('z', DType::Int32, [6]), DType::Int32) - 1] as $what => $f) {
        try { rules_compute($p, $f($na), ['a' => $in['a'], 'z' => Tensor::fromArray([0, 0, 0, 0, 0, 0], DType::Int32)]); echo "int $what: no error\n"; }
        catch (Throwable $e) { echo "int $what: ", get_class($e), ': ', $e->getMessage(), "\n"; }
    }
    // inputs: a stride-0 view (broadcastTo), a read-only buffer, a transposed view: computed as their values, as Inputs and as operands
    $row = Tensor::fromArray([1.0, 2.0, 3.0], DType::Float32);
    $views = ['stride 0' => $row->broadcastTo([2, 3]), 'read-only' => Buffer::fromString(pack('g*', 1, 2, 3, 4, 5, 6), false)->view(DType::Float32, [2, 3]),
        'transposed' => Tensor::fromArray([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]], DType::Float32)->transpose()];
    $xin = new Input('v', DType::Float32, [2, 3]);
    foreach ($views as $what => $t) {
        $want = array_map(fn($r) => array_map(fn($v) => $v * 2 + 1, $r), $t->toArray());
        rules_line("input $what", rules_compute($p, $xin * 2.0 + 1.0, ['v' => $t]), $want);
        rules_line("operand $what", rules_compute($p, new Input('o', DType::Float32, [2, 3]) * 0.0 + $t * 2.0 + 1.0, ['o' => Tensor::fromArray([[0, 0, 0], [0, 0, 0]], DType::Float32)]), $want);
    }
    error_reporting($prev);
}
