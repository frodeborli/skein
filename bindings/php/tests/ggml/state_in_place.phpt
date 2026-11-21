--TEST--
ggml: states updated in place (round 83): a run whose destination for a result is exactly an input's memory (computeInto() with a state as its own destination) computes the result there, after every read of the old state, also by results that are views of the old state or read it late; two states of the same size (two layers) swapped between runs, a destination that is another tensor, and a destination that is the other state: every step as the reference backend
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Graph, Input, Project};
use Skein\{Concat, Contiguous, Slice, Sum};
function f32(array $shape, int $seed): Buffers\Tensor { mt_srand($seed); $v = []; for ($i = 0; $i < array_product($shape); $i++) $v[] = mt_rand() / mt_getrandmax() - 0.5; return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); }
$a = new Input('a', DType::Float32, [8, 64]); $b = new Input('b', DType::Float32, [8, 64]); $x = new Input('x', DType::Float32, [1, 64]);
// a: a recurrent state (its new value reads the old one); b: a convolution's window (the last 8 rows of [old; x]); y reads the old a after
// both are made, z is a row of the old b (a view of it)
// (round 83: z, a row of the old b, came out as the new b's row: results that are views of an input are copied out first now)
$outs = ['a2' => $a * 0.5 + $x, 'b2' => new Slice(new Concat([$b, $x], 0), [[1, 9]]), 'y' => new Sum($a, 0) + new Sum($b * $b, 0)];
foreach (['with z' => new Graph($outs + ['z' => new Contiguous(new Slice($b, [[3, 4]]))]), 'without z' => new Graph($outs)] as $gname => $g)
foreach (Skein\backends()['ggml'] as $name) {
    $withZ = $gname === 'with z';
    $d = new Skein\ggml\Device($name);
    $gp = new Project(backend: 'ggml', options: ['device' => $name]);
    $st = [f32([8, 64], 1)->to($d), f32([8, 64], 2)->to($d)];
    $host = [f32([8, 64], 1), f32([8, 64], 2)];
    $other = f32([8, 64], 3)->to($d);
    $bad = 0;
    // [the state read as a, the one read as b, where a2 goes (0, 1: the state; 2: another tensor), where b2 goes]
    foreach ([[0, 1, 0, 1], [0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 2, 1], [0, 1, 1, 0], [0, 1, 0, 1]] as $step => [$ia, $ib, $da, $db]) {
        $in = ['x' => f32([1, 64], 10 + $step)];
        $want = (new Project(backend: 'reference'))->compute($g, $in + ['a' => $host[$ia], 'b' => $host[$ib]]);
        $want = array_map(fn($t) => (new Contiguous($t))->compute(), $want);
        $dst = fn($k) => $k === 2 ? $other : $st[$k];
        $y = Buffer::fromString(str_repeat("\0", 256))->view(DType::Float32, [64]);
        $z = Buffer::fromString(str_repeat("\0", 256))->view(DType::Float32, [1, 64]);
        $gp->computeInto($g, ['a2' => $dst($da), 'b2' => $dst($db), 'y' => $y] + ($withZ ? ['z' => $z] : []), $in + ['a' => $st[$ia], 'b' => $st[$ib]]);
        if ($da !== 2) $host[$da] = $want[0]; else $hostOther = $want[0];
        $host[$db] = $want[1];
        $back = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
        $err = 0.0;
        foreach (array_slice([[$dst($da), $want[0]], [$dst($db), $want[1]], [$y, $want[2]], [$z, $want[3] ?? null]], 0, $withZ ? 4 : 3) as [$p, $q]) {
            $u = $back($p); $v = array_values(unpack('g*', $q->buffer->toString()));
            foreach ($u as $j => $w) $err = max($err, abs($w - $v[$j]));
        }
        if ($err > 1e-4) { $bad++; echo "$name step $step: differs by $err\n"; }
        if ($da === 2) { [$st[0], $other] = [$other, $st[0]]; $host[0] = $hostOther; }   // (the other tensor is now the state)
    }
    echo "$gname, $name: ", $bad ? "$bad steps wrong" : "every step as the reference", "\n";
}
?>
--EXPECTREGEX--
(with(out)? z, ggml-[a-z]+:\d+: every step as the reference\n?)+
