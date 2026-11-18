<?php // SPDX-License-Identifier: MIT OR Apache-2.0
/* Scan: loops and the same loops unrolled by hand (shared by scan.phpt and pjrt/scan.phpt) */
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\grad;
use Skein\{Arange, Cast, MatMul, Reshape, Scan, Slice, Sum, Take, Tanh};

function scan_cases(): array
{
    mt_srand(3);
    $r = fn(array $s, $sc = 0.5) => Buffer::fromString(pack('e*', ...array_map(fn() => (mt_rand() / mt_getrandmax() - 0.5) * $sc * 2, range(1, array_product($s)))))->view(DType::Float64, $s);
    $L = 3;
    $W = new Input('W', DType::Float64, [$L, 4, 4]); $h0 = new Input('h0', DType::Float64, [2, 4]); $s = new Input('s', DType::Float64, []);
    $b = $r([4]);   /* a captured tensor the body reads */
    $idx = Buffer::fromString(pack('q*', 2, 0, 3))->view(DType::Int64, [$L]);   /* integer rows */
    $row = fn(Input $x, int $i) => new Reshape(new Slice($x, [[$i, $i + 1]]), array_slice($x->shape->toArray(), 1));
    $cases = [];
    foreach ([false, true] as $rev) {
        /* the body: h' = tanh(h W_i * s + b) (+ column idx_i of h), stacked: the row sums of h; s is an input of the graph read inside (hoisted) */
        $ix = new Cast($idx, DType::Int64);
        $sc = new Scan(function (array $c, callable $rw) use ($W, $ix, $s, $b) {
            $hp = $c['h'];
            return [['h' => new Tanh(new MatMul($hp, $rw($W)) * $s + $b) + new Reshape(new Take($hp, new Reshape($rw($ix), [1]), 1), [2, 1])], ['y' => new Sum($hp * 2.0, 1)]];
        }, ['h' => $h0], $L, $rev);
        $r2 = [$sc->carries['h'], $sc->values['y']];
        $loss = new Sum($r2[0] ** 2) + new Sum($r2[1] * $r2[1] * new Reshape(new Arange(1, $L + 1, 1, DType::Float64), [$L, 1]));
        $h = $h0; $ys = [];
        foreach ($rev ? range($L - 1, 0, -1) : range(0, $L - 1) as $i) {
            $ys[$i] = new Sum($h * 2.0, 1);
            $h = new Tanh(new MatMul($h, $row($W, $i)) * $s + $b) + new Reshape(new Take($h, new Reshape(new Slice(new Cast($idx, DType::Int64), [[$i, $i + 1]]), [1]), 1), [2, 1]);
        }
        ksort($ys);
        $loss2 = new Sum($h ** 2);
        foreach ($ys as $i => $y) $loss2 = $loss2 + new Sum($y * $y) * (float)($i + 1);
        $name = $rev ? 'reverse' : 'forward';
        $g1 = grad($loss, ['W' => $W, 'h0' => $h0, 's' => $s]); $g2 = grad($loss2, ['W' => $W, 'h0' => $h0, 's' => $s]);
        $cases[$name] = [['l' => $loss, 'ys' => $r2[1], 'gW' => $g1['W'], 'gh' => $g1['h0'], 'gs' => $g1['s']], ['l' => $loss2, 'gW' => $g2['W'], 'gh' => $g2['h0'], 'gs' => $g2['s']]];
    }
    return [$cases, ['W' => $r([$L, 4, 4], 1.0), 'h0' => $r([2, 4], 1.0), 's' => Buffer::fromString(pack('e', 0.7))->view(DType::Float64, [])]];
}

function scan_check(string $backend, float $tol): void
{
    [$cases, $in] = scan_cases();
    $fl = function ($t) { $o = []; $a = [$t->to(Buffers\CpuDevice::get())->toArray()]; array_walk_recursive($a, function ($x) use (&$o) { $o[] = $x; }); return $o; };
    foreach ($cases as $name => [$a, $u]) {
        $ga = new Graph($a); $gb = new Graph($u);
        $ra = array_combine(array_keys($a), (new Skein\Project(backend: $backend))->compute($ga, $in));
        $rb = array_combine(array_keys($u), (new Skein\Project(backend: $backend))->compute($gb, $in));
        $worst = 0.0;
        foreach (['l', 'gW', 'gh', 'gs'] as $k) foreach (array_map(null, $fl($ra[$k]), $fl($rb[$k])) as [$p, $q]) $worst = max($worst, abs($p - $q) / (1 + abs($q)));
        printf("%s: the loss and the gradients of W, h0 and s %s; stacked %s\n", $name, $worst <= $tol ? 'as unrolled' : "off by $worst", json_encode($ra['ys']->shape->toArray()));
    }
}
