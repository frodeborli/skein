<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* WhileLoop, Cond, CustomVjp: cases shared by control.phpt (gradients against finite differences, Float64, the reference backend)
 * and the backends' tests (the same values and gradients as the reference backend). Each case: inputs, a function of them as Inputs returning a
 * list of results (as grad.inc's gfd_check() takes it). */
use Buffers\{Buffer, DType, Tensor};
use Skein\Input;
use function Skein\grad;
use Skein\{Arange, Cast, Cond, Cos, CustomVjp, Exp, Less, MatMul, Max, Maximum, Reshape, Sin, Sum, Tanh, WhileLoop};

function ctl_scalar(float $v, DType $dt = DType::Float64): Tensor
{
    return (new Cast(Buffer::fromString(pack('e', $v))->view(DType::Float64, []), $dt))->compute();
}

/** a 0-d Int64 constant expression */
function ctl_int(int $v): Skein\Expression
{
    return new Cast($v, DType::Int64);
}

/** h' = tanh(h W s + b) + h / 2 while n < limit and sum(h^2) < 50, at most $max iterations (W and s inputs read inside: hoisted; b a captured tensor) */
function ctl_rnn(array $i, int $max, float $limit = 4.5): array
{
    $dt = $i['h0']->dtype;
    $b = (new Cast(Buffer::fromString(pack('e*', 0.1, -0.2, 0.3))->view(DType::Float64, [3]), $dt))->compute();
    $loop = new WhileLoop(
        fn($c) => new Less(new Maximum(new Cast($c['n'], $dt) * (1.0 / $limit), new Sum($c['h'] * $c['h']) * (1.0 / 50.0)), 1.0),   /* (n < limit and sum(h^2) < 50, without Bool arithmetic) */
        fn($c) => ['h' => new Tanh(new MatMul($c['h'], $i['W']) * $i['s'] + $b) + $c['h'] * 0.5, 'n' => $c['n'] + 1],
        ['h' => $i['h0'], 'n' => ctl_int(0)], $max);
    return array_values($loop->carries);
}

/** Newton's iteration for sqrt(a) (elementwise), until |x^2 - a| < 1e-9 everywhere: a data-dependent number of iterations */
function ctl_newton(Skein\Expression $a, int $max): array
{
    $err = function (array $c) use ($a) { $d = $c['x'] * $c['x'] - $a; return new Max(new Maximum($d, -$d)); };
    $loop = new WhileLoop(fn($c) => new Less(1e-9, $err($c)), fn($c) => ['x' => ($c['x'] + $a / $c['x']) * 0.5, 'k' => $c['k'] + 1], ['x' => $a + 1.0, 'k' => ctl_int(0)], $max);
    return array_values($loop->carries);
}

/** exp(a) * c or sin(a) * c^2 by the sign of sum(a): either branch, the values from outside (c) hoisted */
function ctl_branch(array $i): Skein\Expression
{
    return new Cond(new Less(new Sum($i['a']), 0.0), fn($o) => new Exp($o['a']) * $i['c'], fn($o) => new Sin($o['a']) * $i['c'] * $i['c'], ['a' => $i['a']]);
}

function ctl_cases(DType $dt = DType::Float64): array
{
    mt_srand(11);
    $x = fn($s, $sc = 1.0, $o = 0.0) => (new Cast(gfd_rand($s, $sc, $o), $dt))->compute();
    $rnn = ['h0' => $x([2, 3]), 'W' => $x([3, 3]), 's' => ctl_scalar(0.8, $dt)];
    return [
        'while_loop: an RNN to a limit (an integer carry; values from outside)' => [$rnn, fn($i) => ctl_rnn($i, 10)],
        'while_loop: stopped by max_trips' => [$rnn, fn($i) => ctl_rnn($i, 3, 100.0)],
        'while_loop: Newton square roots (data-dependent count)' => [['a' => $x([4], 1.0, 2.0)], fn($i) => ctl_newton($i['a'], 50)],
        'cond: true branch' => [['a' => $x([3], 0.5, -1.0), 'c' => ctl_scalar(1.5, $dt)], fn($i) => ctl_branch($i)],
        'cond: false branch' => [['a' => $x([3], 0.5, 1.0), 'c' => ctl_scalar(1.5, $dt)], fn($i) => ctl_branch($i)],
        'cond inside a while_loop' => [['h0' => $x([3], 0.3), 'c' => ctl_scalar(0.7, $dt)], function ($i) {
            $step = fn($h) => new Cond(new Less(new Sum($h), 0.5), fn($o) => $o['a'] * $i['c'] + 0.3, fn($o) => new Sin($o['a']) * $i['c'], ['a' => $h]);
            return array_values((new WhileLoop(fn($c) => new Less($c['n'], 6), fn($c) => ['h' => $step($c['h']), 'n' => $c['n'] + 1], ['h' => $i['h0'], 'n' => ctl_int(0)], 8))->carries);
        }],
        'while_loop inside cond' => [['a' => $x([4], 1.0, 2.0)], function ($i) {
            return [new Cond(new Less(0.0, new Sum($i['a'])), fn($o) => ctl_newton($o['a'], 50)[0], fn($o) => $o['a'] * 2.0, ['a' => $i['a']])];
        }],
        'custom_vjp: sin(u) w with its own exact gradient' => [['u' => $x([3]), 'w' => $x([3])], function ($i) {
            return [new CustomVjp(fn($a) => new Sin($a['u']) * $a['w'], fn($a, $out, $ct) => ['u' => $ct * new Cos($a['u']) * $a['w'], 'w' => $ct * new Sin($a['u'])], ['u' => $i['u'], 'w' => $i['w']])];
        }],
        'grad of grad through a while_loop (second order)' => [['a' => $x([3], 1.0, 2.0)], function ($i) {
            $r = ctl_newton($i['a'], 50)[0];
            return grad(new Sum(new Sin($r) * $r), ['a' => $i['a']])['a'];
        }],
    ];
}

/** the results and the gradients of every case on $backend (with $options) against the reference backend's (Float32 values) */
function ctl_check(string $backend, float $tol, array $options = []): void
{
    foreach (ctl_cases(DType::Float32) as $name => [$vals, $f]) {
        if (str_starts_with($name, 'grad of grad')) continue;
        $ins = [];
        foreach ($vals as $k => $t) $ins[$k] = new Input($k, $t->dtype, $t->shape->toArray());
        $outs = $f($ins);
        if (!is_array($outs)) $outs = [$outs];
        $loss = null; $named = [];
        foreach ($outs as $j => $o) {
            $named["o$j"] = $o;
            if ($o->dtype !== DType::Float32) continue;
            $t = new Sum($o * new Cos(new Cast(new Reshape(new Arange(0, (int)array_product($o->shape->toArray())), $o->shape->toArray()), DType::Float32)));
            $loss = $loss === null ? $t : $loss + $t;
        }
        foreach (grad($loss, $ins) as $k => $g) $named["g$k"] = $g;
        $g = new Skein\Graph($named);
        $a = array_combine(array_keys($named), (new Skein\Project(backend: $backend, options: $options))->compute($g, $vals));
        $b = array_combine(array_keys($named), (new Skein\Project(backend: 'reference'))->compute($g, $vals));
        $worst = 0.0;
        foreach ($named as $k => $_) foreach (array_map(null, gfd_flat($a[$k]->to(Buffers\CpuDevice::get())), gfd_flat($b[$k])) as [$p, $q]) $worst = \max($worst, abs($p - $q) / (1 + abs($q)));
        printf("%s: %s\n", $name, $worst <= $tol ? 'as the reference backend' : "off by $worst");
    }
}
