--TEST--
tensor parallelism (tp round 3): the placement 'tensor' over k devices splits a graph by its products (the partitioner, core/src/tp.cpp) and runs
the parts with the collectives through host memory (the generic path), on the reference backend listed k times. A decoder layer of primitives
(rms_norm, q/k/v, heads by reshape and permute, softmax attention, the output projection, a SwiGLU MLP, residuals) gives the reference's values
with Megatron's two all-reduces and no all-gather, each device holding its part of the weights (uneven over 3: 256/256/192 rows of a 704-row
weight). A BFloat16 product's partials are summed in Float32 in device order and rounded once: the bits of one device, the same every run. A
device that never reaches a collective fails the run after the group's timeout, naming it: no device waits for ever
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--INI--
memory_limit=512M
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, MatMul, Permute, Reshape, Silu, Softmax, RmsNorm};
$f32 = fn(array $v, array $shape) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape);
$w = fn($r, $c, $s) => $f32(array_map(fn($i) => sin($i * 0.013 + $s) / 16, range(0, $r * $c - 1)), [$r, $c]);
$lin = fn($x, $W) => new MatMul($x, new Permute($W, [1, 0]));
$tp = fn(int $k, array $more = []) => new Project(backend: 'auto', options: ['devices' => array_fill(0, $k, 'reference:cpu'), 'placement' => 'tensor'] + $more);
$diff = function (array $a, array $b) { $m = 0; foreach ($a as $r => $row) foreach ($row as $c => $v) $m = max($m, abs($v - $b[$r][$c])); return $m; };

// a decoder layer of primitives
$T = 5; $h = 8; $hd = 32; $H = $h * $hd; $F = 704;
$heads = fn($x) => new Permute(new Reshape($x, [$T, $h, $hd]), [1, 0, 2]);
$x = new Input('x', DType::Float32, [$T, $H]);
$a = new RmsNorm($x, $f32(array_map(fn($i) => 1 + 0.01 * $i, range(0, $H - 1)), [$H]));
$q = $heads($lin($a, $w($H, $H, 1))); $kk = $heads($lin($a, $w($H, $H, 2))); $v = $heads($lin($a, $w($H, $H, 3)));
$o = new Reshape(new Permute(new MatMul(new Softmax(new MatMul($q, new Permute($kk, [0, 2, 1])) * (1 / sqrt($hd))), $v), [1, 0, 2]), [$T, $H]);
$x2 = $lin($o, $w($H, $H, 4)) + $x;
$G = new Graph(['y' => $lin(new Silu($lin($x2, $w($F, $H, 5))) * $lin($x2, $w($F, $H, 6)), $w($H, $F, 7)) + $x2]);
$in = ['x' => $f32(array_map(fn($i) => cos($i * 0.07), range(0, $T * $H - 1)), [$T, $H])];
$ref = (new Project(backend: 'reference'))->compute($G, $in)[0]->toArray();
$all = 4 * (4 * $H * $H + 3 * $F * $H) + 4 * $H;   // (the products' weights, and the norm's, which every device holds)
foreach ([2, 3, 4] as $k) {
    $p = $tp($k);
    $d = $diff($p->compute($G, $in)[0]->toArray(), $ref);
    $pl = $p->placement($G, $in);
    printf("decoder layer over %d: %s; %d all-reduces, %d all-gathers; the weights split, none held twice: %s\n", $k, $d < 1e-5 ? 'the reference\'s values' : "differs by $d",
        $pl['all_reduces'], $pl['all_gathers'], array_sum($pl['weights']) === $all + ($k - 1) * 4 * $H && min($pl['weights']) > 0 ? 'yes' : json_encode($pl['weights']));
}

// BFloat16: the row split's partials in Float32, rounded once
$bf = fn(array $v) => implode('', array_map(fn($z) => pack('v', unpack('V', pack('g', $z))[1] >> 16), $v));
$wb = fn($r, $c, $s) => Buffer::fromString($bf(array_map(fn($i) => sin($i * 0.013 + $s) / 16, range(0, $r * $c - 1))))->view(DType::BFloat16, [$r, $c]);
$xb = new Input('x', DType::BFloat16, [4, $H]);
$GB = new Graph(['y' => $lin(new Silu($lin($xb, $wb($F, $H, 1))) * $lin($xb, $wb($F, $H, 2)), $wb($H, $F, 3))]);
$inb = ['x' => Buffer::fromString($bf(array_map(fn($i) => cos($i * 0.07), range(0, 4 * $H - 1))))->view(DType::BFloat16, [4, $H])];
$one = (new Project(backend: 'reference'))->compute($GB, $inb)[0]->toArray();
$p = $tp(3);
$r1 = $p->compute($GB, $inb)[0]->toArray(); $r2 = $p->compute($GB, $inb)[0]->toArray();
printf("BFloat16 over 3: one device's bits: %s; the same every run: %s; weights per device %s\n", $r1 === $one ? 'yes' : 'no', $r1 === $r2 ? 'yes' : 'no', json_encode($p->placement($GB, $inb)['weights']));

// a device that never arrives
$t0 = microtime(true);
try { $tp(3, ['tp_timeout_ms' => 200, 'tp_test_late_rank' => 2])->compute($G, $in); echo "late device: ran\n"; }
catch (Throwable $e) { printf("late device: failed within %s: %s\n", microtime(true) - $t0 < 5 ? 'seconds' : 'too long', preg_match('/waited 200 ms at the all-reduce \d+ .* for device 2, which never arrived/', $e->getMessage()) ? 'device 2 named' : $e->getMessage()); }
?>
--EXPECT--
decoder layer over 2: the reference's values; 2 all-reduces, 0 all-gathers; the weights split, none held twice: yes
decoder layer over 3: the reference's values; 2 all-reduces, 0 all-gathers; the weights split, none held twice: yes
decoder layer over 4: the reference's values; 2 all-reduces, 0 all-gathers; the weights split, none held twice: yes
BFloat16 over 3: one device's bits: yes; the same every run: yes; weights per device [393216,393216,294912]
late device: failed within seconds: device 2 named
