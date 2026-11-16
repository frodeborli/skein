<?php
/* while_loop_op(), cond_op(), custom_vjp_op(): cases shared by control.phpt (gradients against finite differences, Float64, the reference backend)
 * and the backends' tests (the same values and gradients as the reference backend). Each case: inputs, a function of them as Inputs returning a
 * list of results (as grad.inc's gfd_check() takes it). */
use Buffers\{Buffer, DType, Tensor};
use Skein\Input;
use function Skein\{while_loop_op, cond_op, custom_vjp_op, matmul, tanh, sin, cos, exp, sum, less, where, cast, reshape, grad, sqrt};

function ctl_scalar(float $v, DType $dt = DType::Float64): Tensor
{
    return cast(Buffer::fromString(pack('e', $v))->view(DType::Float64, []), $dt)->compute();
}

/** a 0-d Int64 constant expression */
function ctl_int(int $v): Skein\Expression
{
    return cast($v, DType::Int64);
}

/** h' = tanh(h W s + b) + h / 2 while n < limit and sum(h^2) < 50, at most $max iterations (W and s inputs read inside: hoisted; b a captured tensor) */
function ctl_rnn(array $i, int $max, float $limit = 4.5): array
{
    $dt = $i['h0']->dtype;
    $b = cast(Buffer::fromString(pack('e*', 0.1, -0.2, 0.3))->view(DType::Float64, [3]), $dt)->compute();
    $h = new Input('ctl.h', $dt, [2, 3]); $n = new Input('ctl.n', DType::Int64, []);
    $pred = less(Skein\maximum(cast($n, $dt) * (1.0 / $limit), sum($h * $h) * (1.0 / 50.0)), 1.0);   /* (n < limit and sum(h^2) < 50, without Bool arithmetic) */
    return while_loop_op($pred, [tanh(matmul($h, $i['W']) * $i['s'] + $b) + $h * 0.5, $n + 1], [$h, $n], [$i['h0'], ctl_int(0)], $max);
}

/** Newton's iteration for sqrt(a) (elementwise), until |x^2 - a| < 1e-9 everywhere: a data-dependent number of iterations */
function ctl_newton(Skein\Expression $a, int $max): array
{
    $x = new Input('ctl.x', $a->dtype, $a->shape->toArray()); $n = new Input('ctl.k', DType::Int64, []);
    $d = $x * $x - $a;
    $err = Skein\max(Skein\maximum($d, -$d));
    return while_loop_op(less(1e-9, $err), [($x + $a / $x) * 0.5, $n + 1], [$x, $n], [$a + 1.0, ctl_int(0)], $max);
}

/** exp(a) * c or sin(a) * c^2 by the sign of sum(a): either branch, the values from outside (c) hoisted */
function ctl_branch(array $i): Skein\Expression
{
    $a = new Input('ctl.a', $i['a']->dtype, $i['a']->shape->toArray());
    return cond_op(less(sum($i['a']), 0.0), [exp($a) * $i['c']], [sin($a) * $i['c'] * $i['c']], [$a], [$i['a']])[0];
}

function ctl_cases(DType $dt = DType::Float64): array
{
    mt_srand(11);
    $x = fn($s, $sc = 1.0, $o = 0.0) => cast(gfd_rand($s, $sc, $o), $dt)->compute();
    $rnn = ['h0' => $x([2, 3]), 'W' => $x([3, 3]), 's' => ctl_scalar(0.8, $dt)];
    return [
        'while_loop: an RNN to a limit (an integer carry; values from outside)' => [$rnn, fn($i) => ctl_rnn($i, 10)],
        'while_loop: stopped by max_trips' => [$rnn, fn($i) => ctl_rnn($i, 3, 100.0)],
        'while_loop: Newton square roots (data-dependent count)' => [['a' => $x([4], 1.0, 2.0)], fn($i) => ctl_newton($i['a'], 50)],
        'cond: true branch' => [['a' => $x([3], 0.5, -1.0), 'c' => ctl_scalar(1.5, $dt)], fn($i) => ctl_branch($i)],
        'cond: false branch' => [['a' => $x([3], 0.5, 1.0), 'c' => ctl_scalar(1.5, $dt)], fn($i) => ctl_branch($i)],
        'cond inside a while_loop' => [['h0' => $x([3], 0.3), 'c' => ctl_scalar(0.7, $dt)], function ($i) {
            $h = new Input('ctl.ch', $i['h0']->dtype, [3]); $n = new Input('ctl.cn', DType::Int64, []);
            $a = new Input('ctl.ca', $i['h0']->dtype, [3]);
            $step = cond_op(less(sum($h), 0.5), [$a * $i['c'] + 0.3], [sin($a) * $i['c']], [$a], [$h])[0];
            return while_loop_op(less($n, 6), [$step, $n + 1], [$h, $n], [$i['h0'], ctl_int(0)], 8);
        }],
        'while_loop inside cond' => [['a' => $x([4], 1.0, 2.0)], function ($i) {
            $a = new Input('ctl.wa', $i['a']->dtype, [4]);
            return cond_op(less(0.0, sum($i['a'])), [ctl_newton($a, 50)[0]], [$a * 2.0], [$a], [$i['a']]);
        }],
        'custom_vjp: sin(u) w with its own exact gradient' => [['u' => $x([3]), 'w' => $x([3])], function ($i) {
            $u = new Input('ctl.u', $i['u']->dtype, [3]); $w = new Input('ctl.w', $i['w']->dtype, [3]);
            $f = sin($u) * $w; $ct = new Input('ctl.ct', $i['u']->dtype, [3]);
            return custom_vjp_op([$f], [$u, $w], [$ct], [$ct * cos($u) * $w, $ct * sin($u)], [$i['u'], $i['w']]);
        }],
        'grad of grad through a while_loop (second order)' => [['a' => $x([3], 1.0, 2.0)], function ($i) {
            $r = ctl_newton($i['a'], 50)[0];
            return grad(sum(sin($r) * $r), ['a' => $i['a']])['a'];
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
            $t = sum($o * cos(cast(reshape(Skein\arange(0, (int)array_product($o->shape->toArray())), $o->shape->toArray()), DType::Float32)));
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
