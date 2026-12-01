--TEST--
ggml: attention over the keys in use (attention_length used) of BFloat16 and Float32 caches, layers of it in one plan, run first at a short length and then at longer ones: as the reference backend (round 100: the graph was laid out at the first run's length and the layout kept; ggml-cuda's flash attention converts keys and values that are not Float16 into memory after its result, sized from their length at the layout, and wrote past it at the longer lengths: NaN logits of every BFloat16 checkpoint from about 2,300 positions)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{AttentionKv, Cast, Graph, Input, Project, Slice};
function rnd(array $shape, int $seed): Buffers\Tensor { mt_srand($seed); $v = []; for ($i = 0; $i < array_product($shape); $i++) $v[] = mt_rand() / mt_getrandmax() - 0.5; return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); }
[$T, $H, $Hk, $D, $MAX, $LAYERS] = [64, 4, 2, 128, 2048, 4];
$ref = new Project(backend: 'reference');   // (every other computation on the reference backend: a ggml plan run in between lays the graph out again)
foreach ([DType::BFloat16, DType::Float32] as $cdt) {
    $x = new Input('x', DType::Float32, [1, $T, $H * $D]);
    $pos = new Input('pos', DType::Int64, [1]);
    $outs = [];
    for ($l = 0; $l < $LAYERS; $l++) {
        $k = new Slice($x, [[null, null], [null, null], [0, $Hk * $D]]) * (0.5 + $l);
        $v = new Slice($x, [[null, null], [null, null], [$Hk * $D, 2 * $Hk * $D]]) - (0.25 * $l);
        $a = new AttentionKv($x, new Cast($k, $cdt), new Cast($v, $cdt), new Input("kc$l", $cdt, [1, $MAX, $Hk, $D]), new Input("vc$l", $cdt, [1, $MAX, $Hk, $D]), $pos, $H, $Hk, 1 / sqrt($D), 0, 'positions');
        [$o, $outs["kc$l"], $outs["vc$l"]] = array_values($a->results);
        $x = $x + $o;
    }
    $g = new Graph(['x' => $x] + $outs);
    foreach (Skein\backends()['ggml'] as $dev) {
        if (str_starts_with($dev, 'ggml-rpc')) continue;
        $p = new Project(backend: 'ggml', options: ['device' => $dev]);
        $d = new Skein\ggml\Device($dev);
        $host = $caches = [];   // (the caches on the device, the same tensors every run, each its own destination: as a Generator holds them)
        for ($l = 0; $l < $LAYERS; $l++) foreach (['kc' => 100, 'vc' => 200] as $c => $seed) { $host["$c$l"] = $ref->compute(new Cast(rnd([1, $MAX, $Hk, $D], $seed + $l), $cdt)); $caches["$c$l"] = $host["$c$l"]->to($d); }
        $worst = 0.0;
        $out = Buffer::fromString(str_repeat("\0", 4 * $T * $H * $D))->view(DType::Float32, [1, $T, $H * $D]);   // (and the same destination: every tensor bound as at the last run)
        foreach ([0, 1900, 1200] as $r => $at) {   // (one plan: the first run short, the next ones longer)
            $in = ['x' => rnd([1, $T, $H * $D], 10 + $r), 'pos' => Buffer::fromString(pack('q', $at))->view(DType::Int64, [1])];
            $want = $ref->compute($g, $in + $host);
            $p->computeInto($g, ['x' => $out] + $caches, $in + $caches);
            $names = array_keys($g->outputs);
            foreach ($names as $k => $nm) if ($nm !== 'x') $host[$nm] = $ref->compute(new Skein\Contiguous($want[$k]));
            $w0 = array_merge(...$want[0]->jsonSerialize()[0]);
            $got = array_merge(...$out->jsonSerialize()[0]);
            foreach ($w0 as $j => $w) $worst = max($worst, is_nan($got[$j]) ? INF : abs($got[$j] - $w) / max(1.0, abs($w)));
        }
        echo "{$cdt->name} $dev: ", $worst < ($cdt === Buffers\DType::BFloat16 ? 5e-2 : 2e-2) ? 'as the reference' : "differs by $worst", "\n"; // (BFloat16 5e-2: ggml-vulkan's flash attention over BFloat16 caches is 2.2e-2 from the reference, cut or whole: its numerics)
    }
}
?>
--EXPECTREGEX--
(BFloat16 ggml-[a-z]+:\d+: as the reference\n)+(Float32 ggml-[a-z]+:\d+: as the reference\n?)+
