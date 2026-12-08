<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, Tensor};
use Skein\{Abs, Angle, Complex, Conj, Exp, Graph, Imag, Input, MatMul, Real, Sum, ViewAsComplex, ViewAsReal};
use Skein\fft\{Fft, Ifft};

/* (widen round 15) complex dtypes: Complex64 and Complex128 tensors, their parts, arithmetic, products, transforms and gradients with torch's
 * convention (the conjugate Wirtinger derivative: for a real loss L, dL/dz = dL/dre + i dL/dim). Expected values are torch 2.x's */

/** a Complex64 (or Complex128) tensor from [re, im] pairs */
function cx(array $pairs, array $shape, DType $dt = DType::Complex64): Tensor
{
    $flat = [];
    array_walk_recursive($pairs, function ($v) use (&$flat) { $flat[] = $v; });
    return Buffer::fromString(pack($dt === DType::Complex64 ? 'g*' : 'e*', ...$flat))->view($dt, $shape);
}

/** [re, im] pairs of a complex tensor (nested as its shape), rounded to $digits */
function pairs(Tensor $t, int $digits = 5): array
{
    return json_decode(json_encode(array_map_recursive_round($t->toArray(), $digits)), true);
}

function array_map_recursive_round(mixed $v, int $d): mixed
{
    return is_array($v) ? array_map(fn($x) => array_map_recursive_round($x, $d), $v) : round($v, $d) + 0.0;
}

t('complex dtypes (widen round 15): Complex, Real, Imag, Conj, Abs, Angle, the views, and the operators of Complex64 and Complex128 values', function () {
    foreach ([DType::Complex64, DType::Complex128] as $dt) {
        $z = Skein\Expression::of(cx([[3, 4], [-1, 0], [0, -2], [1e-3, 1e-3]], [4], $dt));   /* (an Expression: Skein's operators; a Tensor's are ext-buffers') */
        $f = $dt === DType::Complex64 ? DType::Float32 : DType::Float64;
        $r = P()->compute(new Graph(['re' => new Real($z), 'im' => new Imag($z), 'cj' => new Conj($z), 'abs' => new Abs($z), 'ang' => new Angle($z),
            'mk' => new Complex(new Real($z), new Imag($z) * 2.0), 'ops' => $z * $z + 1.0 - $z / cx([[0, 1]], [1], $dt), 'vr' => new ViewAsReal($z), 'vc' => new ViewAsComplex(new ViewAsReal($z))]));
        [$re, $im, $cj, $abs, $ang, $mk, $ops, $vr, $vc] = $r;
        check($re->dtype === $f && $re->toArray() == [3, -1, 0, 1e-3] || abs($re->toArray()[3] - 1e-3) < 1e-9, "$dt->name re " . json_encode($re->toArray()));
        check($im->toArray()[0] == 4 && $im->toArray()[2] == -2, "$dt->name im " . json_encode($im->toArray()));
        check(pairs($cj) == [[3, -4], [-1, 0], [0, 2], [0.001, -0.001]], "$dt->name conj " . json_encode(pairs($cj)));
        check(round($abs->toArray()[0], 5) == 5.0 && round($abs->toArray()[3], 9) == round(sqrt(2) * 1e-3, 9) && $abs->dtype === $f, "$dt->name abs " . json_encode($abs->toArray()));
        check(round($ang->toArray()[1], 5) == round(M_PI, 5) && round($ang->toArray()[2], 5) == round(-M_PI_2, 5), "$dt->name angle " . json_encode($ang->toArray()));
        check(pairs($mk)[0] == [3, 8], "$dt->name complex " . json_encode(pairs($mk)));
        // z*z + 1 - z/i: (3+4i)^2 = -7+24i; +1 = -6+24i; z/i = 4-3i; -6+24i - (4-3i) = -10+27i
        check(pairs($ops)[0] == [-10, 27], "$dt->name operators " . json_encode(pairs($ops)));
        check($vr->shape->toArray() === [4, 2] && $vr->toArray()[0] == [3, 4] && pairs($vc) == pairs(P()->compute($z)), "$dt->name views " . json_encode($vr->toArray()));
    }
    $ar = new Angle(Tensor::fromArray([-2.0, 0.0, 3.0], DType::Float32));   /* (a real input: pi where negative, in its own dtype) */
    check($ar->dtype === DType::Float32 && round(P()->compute($ar)->toArray()[0], 5) == round(M_PI, 5), 'angle of a real tensor: ' . $ar->dtype->name);
    try { Skein\Expression::of(cx([[1, 1]], [1])) % 2; check(false, '% of a complex'); } catch (TypeError $e) { check(str_contains($e->getMessage(), 'complex'), $e->getMessage()); }
});

t('complex dtypes (widen round 15): products and transforms: a complex matmul, Fft of a complex input is complex (->real, ->imag, ->complex), Ifft inverts it', function () {
    $a = cx([[[1, 2], [3, -1]], [[0, 1], [2, 2]]], [2, 2]);
    $b = cx([[[1, 0], [0, 1]], [[2, -1], [1, 1]]], [2, 2]);
    $m = P()->compute(new MatMul($a, $b));
    // torch: [[(1+2i)(1)+(3-i)(2-i), (1+2i)(i)+(3-i)(1+i)], [(i)(1)+(2+2i)(2-i), (i)(i)+(2+2i)(1+i)]] = [[6-3i, 2+3i], [6+3i, -1+4i]]
    check(pairs($m) == [[[6, -3], [2, 3]], [[6, 3], [-1, 4]]], 'matmul ' . json_encode(pairs($m)));
    $z = cx([[1, 0], [2, 1], [0, -1], [3, 2]], [4]);
    $f = new Fft($z);
    check($f->dtype === DType::Complex64 && $f->real->dtype === DType::Float32, 'Fft of a complex input: ' . $f->dtype->name);
    [$fz, $back] = P()->compute(new Graph(['f' => $f, 'b' => new Ifft($f)]));
    // torch.fft.fft([1, 2+i, -i, 3+2i]) = [6+2i, 1+2i, -4-4i, 1+4i]... (computed: sum = 6+2i; k=1: 1 + (2+i)(-i) + (-i)(-1) + (3+2i)(i) = 1 -2i+1 +i +3i-2 = 0+2i)
    check(pairs($fz)[0] == [6, 2] && pairs($fz)[1] == [0, 2], 'fft ' . json_encode(pairs($fz)));
    check(pairs($back, 4) == [[1, 0], [2, 1], [0, -1], [3, 2]], 'ifft(fft(z)) ' . json_encode(pairs($back, 4)));
    $r = new Fft(Tensor::fromArray([1, 2, 3, 4], DType::Float32));   /* (a real input: the object is the real part, as before) */
    check($r->dtype === DType::Float32 && $r->complex->dtype === DType::Complex64, 'Fft of a real input: ' . $r->dtype->name);
});

t('complex dtypes (widen round 15): gradients are torch\'s (conjugate Wirtinger): d|z|^2 = 2z, d re(z w) = conj(w), through exp, a matmul and the parts', function () {
    $z = new Input('z', DType::Complex64, [3]);
    $w = cx([[1, 2], [0, -1], [3, 0]], [3]);
    $zv = cx([[1, 1], [2, -1], [0.5, 0.25]], [3]);
    $cases = [
        // sum |z|^2: 2z
        'abs2' => [new Sum(new Real($z * new Conj($z))), [[2, 2], [4, -2], [1, 0.5]]],
        // re(sum(z w)): conj(w)
        'zw' => [new Real(new Sum($z * $w)), [[1, -2], [0, 1], [3, 0]]],
        // sum |z|: z / |z|
        'abs' => [new Sum(new Abs($z)), [[1 / sqrt(2), 1 / sqrt(2)], [2 / sqrt(5), -1 / sqrt(5)], [0.5 / sqrt(0.3125), 0.25 / sqrt(0.3125)]]],
        // re(sum(exp(z))): conj(exp(z))
        'exp' => [new Real(new Sum(new Exp($z))), array_map(fn($p) => [exp($p[0]) * cos($p[1]), -exp($p[0]) * sin($p[1])], [[1, 1], [2, -1], [0.5, 0.25]])],
        // im(sum(z)): i
        'imag' => [new Sum(new Imag($z)), [[0, 1], [0, 1], [0, 1]]],
    ];
    foreach ($cases as $what => [$loss, $want]) {
        $g = Skein\grad($loss, ['z' => $z])['z'];
        check($g->dtype === DType::Complex64, "$what: the gradient's dtype " . $g->dtype?->name);
        $gg = new Graph(['g' => $g]);
        $got = pairs(P()->compute($gg, array_intersect_key(['z' => $zv], $gg->inputs))[0], 4);   /* (imag: a constant gradient, no input) */
        check($got == json_decode(json_encode(array_map_recursive_round($want, 4)), true), "$what: " . json_encode($got) . ' want ' . json_encode(array_map_recursive_round($want, 4)));
    }
    /* a complex matmul: L = re(sum(a b)), dL/da = 1 conj(b)^T */
    $a = new Input('a', DType::Complex64, [1, 2]);
    $b = cx([[[1, 1]], [[2, -3]]], [2, 1]);
    $ga = pairs(P()->compute(Skein\grad(new Real(new Sum(new MatMul($a, $b))), ['a' => $a])['a']));   /* (linear in a: no input left) */
    check($ga == [[[1, -1], [2, 3]]], 'matmul: ' . json_encode($ga));
    /* complex(re, im): d/dre = re(g), d/dim = im(g) */
    $x = new Input('x', DType::Float32, [2]);
    $y = new Input('y', DType::Float32, [2]);
    $gr = Skein\grad(new Real(new Sum(new Complex($x, $y) * cx([1, 2], []))), ['x' => $x, 'y' => $y]);   // w[0] = 1+2i: re((x+iy)(1+2i)) = x - 2y
    $v = P()->compute(new Graph($gr));   /* (linear: no input left) */
    check($v[0]->toArray() == [1, 1] && $v[1]->toArray() == [-2, -2], 'complex(): ' . json_encode([$v[0]->toArray(), $v[1]->toArray()]));
});

t('complex dtypes (widen round 15): on ggml (which has no complex numbers) a project of a ggml device and the reference places the complex steps on reference:cpu; a graph on ggml alone says why it cannot', function () {
    $ggml = array_values(array_filter(Skein\backends()['ggml'] ?? [], fn($d) => !str_starts_with($d, 'ggml-rpc')));
    if (!$ggml) { echo "     (skipped: no ggml plugin)\n"; return; }
    $x = new Input('x', DType::Float32, [4]);
    $y = new Abs(new Exp(new Complex($x, $x * 2.0)) * 2.0) + $x;
    $in = ['x' => Tensor::fromArray([0.1, 0.2, -0.3, 0.4], DType::Float32)];
    $want = P()->compute($y, $in)->toArray();
    foreach ($ggml as $d) {
        $p = new Skein\Project(['ggml:' . $d, 'reference:cpu'], prefer: 'accuracy');
        $got = $p->compute($y, $in)->toArray();
        foreach ($want as $i => $v) check(abs($got[$i] - $v) <= 1e-5 * abs($v), "$d: " . json_encode([$got, $want]));
        $where = array_count_values(array_map(fn($s) => (string)$s['target'], $p->placement($y, $in)['stages']));
        check(isset($where['reference:cpu']), "$d: the complex steps' stage " . json_encode($where));
        try { (new Skein\Project(backend: 'ggml', options: ['device' => $d]))->compute($y, $in); check(false, "$d alone: no error"); }
        catch (Throwable $e) { check(stripos($e->getMessage(), 'complex') !== false, "$d alone: " . $e->getMessage()); }
    }
});
