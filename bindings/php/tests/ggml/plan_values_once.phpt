--TEST--
ggml: what is known when a plan is made is a value of the plan, not computed again every run (compiler round 7). A small BFloat16 weight cast to Float32 (a norm's gain) was a copy node every run: 111 launches a decode step of Qwen3-0.6B. A dimension's size was an arange, a scale and a cast to Int32 every run; a generated kernel takes its sizes as operands, and the cost model's measurement made them for the kernel alone (4 launches beside the kernel's one), so the norm of queries and keys, which wins in the model, was declined. A Float32 key or value cast into a Float16 slot pool was a copy before set_rows, which converts by itself: 56 launches a step. Counted: the plan's nodes that compute (computing_nodes).
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{AttentionKv, Cast, Graph, Input, Permute, Project, Reshape, RmsNorm};
$F = function (int $n, float $s) { $v = []; for ($i = 0; $i < $n; $i++) $v[] = sin($i * 0.731 + $s) * (1 + ($i % 17) * 0.1); return $v; };
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$vals = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$H = 4; $D = 32;
$w = array_values((new Project(backend: 'reference'))->compute(new Graph(['w' => new Cast($T32($F($D, 2.0), [$D]), DType::BFloat16)]), []))[0];   // a BFloat16 gain, captured
$x = new Input('x', DType::Float32, ['seq', $H * $D]);
// the norm of a model's queries: the heads split off by a reshape to the run's length, normed, times the gain, the heads first
$g = new Graph(['y' => new Permute(new RmsNorm(new Reshape($x, [new Skein\Dim($x, 0), $H, $D]), new Cast($w, DType::Float32), 1e-6), [1, 0, 2])]);
$bad = []; $seen = 0;
$run = function (string $d, array $in, array $env) use (&$g) {
    foreach ($env as $k => $v) putenv("$k=$v");
    $p = new Project(backend: 'ggml', options: ['device' => $d]);
    $out = $p->compute($g, $in);
    $bi = null;
    foreach ($p->stats($g)['plans'] as $pl) $bi = $pl['backend_info'];
    foreach ($env as $k => $v) putenv($k);
    return [array_values($out)[0], $bi['computing_nodes'] ?? -1, $bi['gen_kernels'] ?? 0];
};
foreach ([1, 5] as $T) {
    $in = ['x' => $T32($F($T * $H * $D, 1.0), [$T, $H * $D])];
    $ref = $vals(array_values((new Project(backend: 'reference'))->compute($g, $in))[0]);
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        $close = function ($t, string $what) use ($ref, $vals, &$bad, $d, $T) {
            $a = $vals($t); $m = 0.0;
            if (count($a) !== count($ref)) { $bad[] = "$d T=$T $what: " . count($a) . ' values'; return; }
            foreach ($a as $i => $v) $m = max($m, abs($v - $ref[$i]) / max(1.0, abs($ref[$i])));
            if (!($m <= 2e-3)) $bad[] = "$d T=$T $what: $m from the reference";
        };
        // 1. the operations: the norm and the product by the gain compute, the gain's cast does not
        [$y, $n1] = $run($d, $in, ['SKEIN_FUSE' => '0']);
        $close($y, 'operations');
        [$y, $n0] = $run($d, $in, ['SKEIN_FUSE' => '0', 'SKEIN_GGML_NO_WEIGHT_CAST_ONCE' => '1']);
        $close($y, 'operations, the cast every run');
        if ($n1 !== $n0 - 1) $bad[] = "$d T=$T: the operations' plan has $n1 nodes that compute; with the gain's cast made every run $n0 (one more expected)";
        // 2. the generated kernel (where the device runs them): its node alone computes
        [$y, $k1, $gen] = $run($d, $in, ['SKEIN_FUSE' => '1']);
        $close($y, 'kernel');
        if ($gen) {
            $seen++;
            if ($k1 !== 1) $bad[] = "$d T=$T: the kernel's plan has $k1 nodes that compute, not the kernel alone";
            [$y, $k0] = $run($d, $in, ['SKEIN_FUSE' => '1', 'SKEIN_GGML_DIM_COMPUTED' => '1']);
            $close($y, 'kernel, sizes computed');
            if ($k0 <= 1) $bad[] = "$d T=$T: with the sizes computed every run the plan has $k0 nodes that compute (the test no longer sees the sizes)";
        }
    }
}
// 3. keys and values cast to Float16 into slot pools (a Generator's decode step): set_rows converts them, the casts are no nodes
[$Hh, $Hk, $Dh, $MAX, $S, $B] = [8, 2, 64, 40, 4, 2];
$ints = fn(array $v) => Buffer::fromString(pack('q*', ...$v))->view(DType::Int64, [count($v)]);
$half = fn(array $sh, float $s) => array_values((new Project(backend: 'reference'))->compute(new Graph(['w' => new Cast($T32($F(array_product($sh), $s), $sh), DType::Float16)]), []))[0];
$xin = ['q' => $T32($F($B * $Hh * $Dh, 1.0), [$B, 1, $Hh * $Dh]), 'k' => $T32($F($B * $Hk * $Dh, 2.0), [$B, 1, $Hk * $Dh]), 'v' => $T32($F($B * $Hk * $Dh, 3.0), [$B, 1, $Hk * $Dh]),
    'kp' => $half([$S, $Hk, $MAX, $Dh], 4.0), 'vp' => $half([$S, $Hk, $MAX, $Dh], 5.0), 'pos' => $ints([5, 30]), 'sl' => $ints([2, 0])];
$I = fn(string $n) => new Input($n, $xin[$n]->dtype, $xin[$n]->shape->toArray());
$g = new Graph(['y' => new AttentionKv($I('q'), new Cast($I('k'), DType::Float16), new Cast($I('v'), DType::Float16), $I('kp'), $I('vp'), $I('pos'), $Hh, $Hk, null, 0, 'heads', $I('sl'))]);
$ref = $vals(array_values((new Project(backend: 'reference'))->compute($g, $xin))[0]);
foreach (Skein\backends()['ggml'] as $d) {
    if (str_starts_with($d, 'ggml-rpc')) continue;
    $nodes = [];
    foreach (['1' => 'the casts copied', '' => 'set_rows converts'] as $copy => $what) {
        $fresh = $xin; foreach (['kp', 'vp'] as $n) $fresh[$n] = $half([$S, $Hk, $MAX, $Dh], $n === 'kp' ? 4.0 : 5.0);   // (the pools are written in place: new ones a run)
        [$y, $nodes[$copy]] = $run($d, $fresh, $copy !== '' ? ['SKEIN_GGML_SLOT_CAST_COPY' => '1'] : []);
        $a = $vals($y); $m = 0.0;
        foreach ($a as $i => $v) $m = max($m, abs($v - $ref[$i]));
        if (count($a) !== count($ref) || !($m <= 4e-3)) $bad[] = "$d slot pools, $what: $m from the reference";
    }
    if ($nodes[''] !== $nodes['1'] - 2) $bad[] = "$d slot pools: {$nodes['']} nodes compute; with the two casts copied {$nodes['1']} (two more expected)";
}
$cuda = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $cuda = true;
echo $bad ? implode("\n", $bad) : (!$cuda || $seen ? 'as the reference; made once' : 'no kernel seen on ggml-cuda'), "\n";
?>
--EXPECT--
as the reference; made once
