--TEST--
ggml-cuda (compiler 4): a training step's AdamW updates and the clip's sum of squares over its gradients run in launches of many tensors, as
torch's fused AdamW and foreach norm do (VisOp::group: 48 a launch), not a few launches per tensor (the chess step: about 600 of its 1,550).
The sum of squares, its total and every weight and moment equal the per-tensor path's to the bit (plans of one parameter each, which nothing
groups): Float32 and BFloat16 gradients, sizes with columns (one part and several) and odd ones, a parameter without a gradient, more
parameters than one launch takes
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--ENV--
SKEIN_PROFILE=none
--INI--
memory_limit=4G
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{Adamw, Cast, Graph, Input, Maximum, Project, Sqrt, Sum};
use function Skein\grad;
$shapes = ['a' => [DType::Float32, [64, 96]], 'b' => [DType::BFloat16, [1000, 77]], 'c' => [DType::Float32, [3]], 'd' => [DType::BFloat16, [2048, 512]]];
for ($i = 0; $i < 50; $i++) $shapes["s$i"] = [DType::Float32, [5, 7]];
$shapes['e'] = [DType::Float32, [37]];   /* (not in the loss: no gradient; its zeros' sum of squares is folded to 0, no leaf of the sum) */
$F = DType::Float32;
$val = function (string $k, DType $dt, array $shape, float $s, float $o) {
    $n = array_product($shape); $h = crc32($k) % 1000;
    $f = Buffer::fromString(pack('g*', ...array_map(fn($i) => $s * sin(0.37 * $i + $h) + $o, range(0, $n - 1))))->view(DType::Float32, $shape);
    return $dt === DType::Float32 ? $f : (new Project(backend: 'reference'))->compute(new Graph(['y' => new Cast(new Input('x', DType::Float32, $shape), $dt)]), ['x' => $f])[0];
};
$in = [];
foreach ($shapes as $k => [$dt, $sh]) {
    $in["p.$k"] = $val("p$k", $dt, $sh, 0.5, 0.0); $in["m.$k"] = $val("m$k", $dt, $sh, 0.01, 0.0); $in["v.$k"] = $val("v$k", $dt, $sh, 0.001, 0.002);
    if ($k !== 'e') $in["x.$k"] = $val("x$k", DType::Float32, $sh, 2.0, 0.1);
}
$in['t'] = Buffer::fromString(pack('g', 3))->view($F, []);
$in['max_norm'] = Buffer::fromString(pack('g', 1.0))->view($F, []);
$inputs = [];   /* (one Input a name in a graph) */
$I = function (string $k) use (&$inputs, $shapes) {
    if ($k === 't' || $k === 'max_norm' || $k === 's') return $inputs[$k] ??= new Input($k, DType::Float32, []);
    return $inputs[$k] ??= new Input($k, $k[0] === 'x' ? DType::Float32 : $shapes[substr($k, 2)][0], $shapes[substr($k, 2)][1]);
};
$loss_of = fn($k) => new Sum(new Cast($I("p.$k"), $F) * $I("x.$k"));
/* the step as Optimizer::updates() writes it: the squares of every gradient summed in Float32, one coefficient, AdamW of each scaled gradient */
$step = function (array $keys, bool $s) use (&$inputs, $I, $loss_of, $F) {
    $inputs = [];
    $loss = null;
    foreach ($keys as $k) if ($k !== 'e') $loss = $loss === null ? $loss_of($k) : $loss + $loss_of($k);
    if ($loss === null) $loss = new Sum(new Cast($I('p.e'), $F) * 0.0);
    $ps = []; foreach ($keys as $k) $ps[$k] = $I("p.$k");
    $gr = grad($loss, $ps);
    $sq = null;
    foreach ($gr as $g) { $w = new Cast($g, $F); $q = new Cast(new Sum($w * $w), $F); $sq = $sq === null ? $q : $sq + $q; }
    $coef = new Maximum($I('max_norm') / (new Sqrt($sq) + 1e-6) * -1.0, -1.0) * -1.0;   /* (min(max_norm / (norm + 1e-6), 1)) */
    $out = ['sq' => $sq, 'coef' => $coef];
    foreach ($gr as $k => $g) {
        $r = new Adamw($I("p.$k"), $g * new Cast($s ? $I('s') : $coef, $g->dtype), $I("m.$k"), $I("v.$k"), $I('t'));
        $out["p.$k"] = $r->p; $out["m.$k"] = $r->m; $out["v.$k"] = $r->v;
    }
    return new Graph($out);
};
$bytes = fn($t) => $t->to(CpuDevice::get())->buffer->toString();
$run = function (Graph $g) use (&$in, $bytes) {
    $p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0']);
    $r = $p->compute($g, array_intersect_key($in, $g->inputs));
    $o = []; foreach (array_keys($g->outputs) as $j => $k) $o[$k] = $bytes($r[$j]);
    $info = json_encode($p->plan($g));
    preg_match('/"multi_tensor":\{"adamw":\[(\d+),(\d+)\],"sumsq":\[(\d+),(\d+)\]\}/', str_replace('\\"', '"', $info), $m);
    return [$o, $m ? array_map('intval', array_slice($m, 1)) : [0, 0, 0, 0]];
};
[$all, $mt] = $run($step(array_keys($shapes), false));
$f32add = fn(float $a, float $b) => unpack('g', pack('g', $a + $b))[1];
$total = null; $bad = [];
foreach (array_keys($shapes) as $k) {
    [$one] = $run($step([$k], false));   /* (one gradient: its sum of squares by the per-tensor path) */
    $sqk = unpack('g', $one['sq'])[1];
    $total = $total === null ? $sqk : $f32add($total, $sqk);
    $in['s'] = Buffer::fromString($all['coef'])->view($F, []);
    [$up] = $run($step([$k], true));     /* (its update by the per-tensor path, of the step's coefficient) */
    foreach (['p', 'm', 'v'] as $w) if ($up["$w.$k"] !== $all["$w.$k"]) $bad[] = "$w.$k";
}
$got = unpack('g', $all['sq'])[1];
echo $got === $total ? "the sum of squares is the per-tensor path's\n" : "the sum of squares differs: $got against $total\n";
echo $bad ? "differ from the per-tensor path: " . implode(' ', array_slice($bad, 0, 8)) . "\n" : "every weight and moment is the per-tensor path's\n";
$n = count($shapes);
printf("AdamW: %d updates in %s launches; sums of squares: %d gradients in %s launches\n", $mt[0], $mt[1] >= 1 && $mt[1] <= 4 ? 'at most 4' : $mt[1], $mt[2], $mt[3] >= 1 && $mt[3] <= 7 ? 'at most 7' : $mt[3]);
if (getenv('SKEIN_TEST_VERBOSE')) echo json_encode($mt), "\n";
?>
--EXPECT--
the sum of squares is the per-tensor path's
every weight and moment is the per-tensor path's
AdamW: 55 updates in at most 4 launches; sums of squares: 54 gradients in at most 7 launches
