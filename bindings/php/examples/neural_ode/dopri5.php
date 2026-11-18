<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/**
 * An adaptive Runge-Kutta solver (Dormand-Prince 5(4), "dopri5") written as one Skein\while_loop: its steps are iterations of the loop, the number
 * of them depends on the values (the error estimate accepts or rejects each step and chooses the next step size). It follows torchdiffeq's
 * dopri5 step for step, so the two give the same trajectory: the initial step of Hairer, Norsett and Wanner (II.4), the error ratio as an RMS
 * norm against atol + rtol * max(|y0|, |y1|), the step size factor min(10, max(0.9 / ratio^(1/5), 0.2)) (no shrinking after an accepted step,
 * and no gradient through it: stop_gradient(), as torchdiffeq computes it under no_grad), FSAL (the last stage of an accepted step is the
 * first of the next: six evaluations of f per step), and the outputs at the requested times by the solver's quartic interpolation (the steps
 * are not cut at those times).
 *
 * grad() of the result is backpropagation through the solver (torchdiffeq's odeint, not its adjoint): the while_loop keeps its carries per step
 * ($maxSteps of them, so that much memory times the state) and the backward loop runs the accepted and rejected steps backwards.
 */

use Buffers\{Buffer, DType, Tensor};
use Skein\Expression;
use Skein\{Abs, BroadcastTo, Cast, Concat, Equal, Less, Maximum, Mean, Minimum, Pow, Reshape, Sqrt, StopGradient, Where, WhileLoop};

/**
 * y at the times $ts (floats, increasing, $ts[0] the start) of dy/dt = $f($t, $y) from $y0: [count($ts), ...shape of $y0], and the number of steps
 * the loop took (accepted and rejected; a 0-d Int64).
 *
 * @return array{0: Expression, 1: Expression}
 */
function dopri5(callable $f, Tensor|Expression $y0, array $ts, float $rtol = 1e-7, float $atol = 1e-9, int $maxSteps = 1000): array
{
    static $alpha = [1 / 5, 3 / 10, 4 / 5, 8 / 9, 1.0, 1.0];
    static $beta = [[1 / 5], [3 / 40, 9 / 40], [44 / 45, -56 / 15, 32 / 9], [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
        [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656], [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84]];
    static $cerr = [35 / 384 - 1951 / 21600, 0, 500 / 1113 - 22642 / 50085, 125 / 192 - 451 / 720, -2187 / 6784 - -12231 / 42400, 11 / 84 - 649 / 6300, -1 / 60];
    static $cmid = [6025192743 / 30085553152 / 2, 0, 51252292925 / 65400821598 / 2, -2691868925 / 45128329728 / 2, 187940372067 / 1594534317056 / 2,
        -1776094331 / 19743644256 / 2, 11237099 / 235043384 / 2];
    $dt = $y0->dtype;
    $shape = $y0->shape->toArray();
    $n = count($ts);
    $s = fn(float $v) => new Cast($v, $dt);
    $rms = fn($x) => new Sqrt(new Mean($x * $x));
    $times = (new Cast(Buffer::fromString(pack('e*', ...$ts))->view(DType::Float64, [$n]), $dt))->compute();
    $col = new Reshape($times, [$n, ...array_fill(0, count($shape), 1)]);   /* the times against the state's axes */
    /* the first step (torchdiffeq's _select_initial_step, order 4) */
    $t0 = $s($ts[0]);
    $f0 = $f($t0, $y0);
    $scale = new Abs($y0) * $rtol + $atol;
    $d0 = $rms($y0 / $scale);
    $d1 = $rms($f0 / $scale);
    $h0 = new Where(new Less(new Minimum($d0, $d1), 1e-5), $s(1e-6), $d0 * 0.01 / new Maximum($d1, 1e-30));
    $f1 = $f($t0 + $h0, $y0 + $f0 * $h0);
    $d2 = $rms(($f1 - $f0) / $scale) / $h0;
    $dm = new Maximum($d1, $d2);
    $h1 = new Where(new Less(1e-15, $dm), new Pow(0.01 / new Maximum($dm, 1e-300), 1 / 5), new Maximum($s(1e-6), $h0 * 1e-3));
    $first = new Minimum($h0 * 100.0, $h1);
    $out0 = new Concat([new Reshape($y0, [1, ...$shape]), new BroadcastTo($s(0.0), [$n - 1, ...$shape])], 0);
    $last = $ts[$n - 1];

    $r = new WhileLoop(
        fn($c) => new Less($c['t'], $last),
        function ($c) use ($f, $alpha, $beta, $cerr, $cmid, $rtol, $atol, $rms, $times, $col, $n, $shape, $s) {
            [$t, $y, $h] = [$c['t'], $c['y'], $c['h']];
            $t1 = $t + $h;
            $k = [$c['f']];
            foreach ($alpha as $i => $a) {
                $yi = $y;
                foreach ($beta[$i] as $j => $b) if ($b != 0) $yi = $yi + $k[$j] * ($h * $b);
                if ($i === 5) $y5 = $yi;
                $k[] = $f($a == 1.0 ? $t1 : $t + $h * $a, $yi);
            }
            $err = null;
            foreach ($cerr as $j => $e) if ($e != 0) $err = $err === null ? $k[$j] * ($h * $e) : $err + $k[$j] * ($h * $e);
            $ratio = $rms($err / (new Maximum(new Abs($y), new Abs($y5)) * $rtol + $atol));
            $accept = new Where(new Less(1.0, $ratio), false, true);   /* ratio <= 1 */
            /* the requested times this step passes: its quartic interpolation there */
            $ym = $y;
            foreach ($cmid as $j => $m) if ($m != 0) $ym = $ym + $k[$j] * ($h * $m);
            [$fa, $fb] = [$k[0], $k[6]];
            $ca = ($fb - $fa) * ($h * 2.0) - ($y5 + $y) * 8.0 + $ym * 16.0;
            $cb = ($fa * 5.0 - $fb * 3.0) * $h + $y * 18.0 + $y5 * 14.0 - $ym * 32.0;
            $cc = ($fb - $fa * 4.0) * $h - $y * 11.0 - $y5 * 5.0 + $ym * 16.0;
            $cd = $fa * $h;
            $x = ($col - $t) / ($t1 - $t);
            $p = $x;
            $interp = $y + $x * $cd;
            foreach ([$cc, $cb, $ca] as $q) { $p = $p * $x; $interp = $interp + $p * $q; }
            $passed = new Where($accept, new Where(new Less($t, $times), new Where(new Less($t1, $times), false, true), false), false);
            $out = new Where(new Reshape($passed, [$n, ...array_fill(0, count($shape), 1)]), $interp, $c['out']);
            /* the next step size (no gradient, as torchdiffeq) */
            $grow = new Minimum($s(10.0), new Maximum(0.9 / new Pow($ratio, 1 / 5), new Where(new Less($ratio, 1.0), $s(1.0), $s(0.2))));
            $hn = new StopGradient($h * new Where(new Equal($ratio, 0.0), $s(10.0), $grow));
            return ['t' => new Where($accept, $t1, $t), 'y' => new Where($accept, $y5, $y), 'f' => new Where($accept, $k[6], $c['f']), 'h' => $hn, 'out' => $out, 'n' => $c['n'] + 1];
        },
        ['t' => $t0, 'y' => $y0, 'f' => $f0, 'h' => $first, 'out' => $out0, 'n' => new Cast(0, DType::Int64)],
        $maxSteps
    );
    return [$r->carries['out'], $r->carries['n']];
}
