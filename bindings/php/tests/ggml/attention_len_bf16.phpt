--TEST--
ggml: attention over the keys in use (attention_length used) of Float32 and BFloat16 caches, a plan run at a short length and then at a longer one: as the reference backend (round 100: the graph's layout was made at the first run's length; ggml-cuda's flash attention converts keys and values that are not Float16 into memory sized from it, and wrote past it at the longer length: NaN logits of Llama 3.1 8B from about 2,300 positions; ggml-vulkan read the cut mask at its row length: off by 0.5 at a sequence's start; ggml-metal's flash attention over the cut views was wrong there too: the whole cache on Metal)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, CpuDevice, DType};
use Skein\{AttentionKv, Cast, Graph, Input, Project};
function rnd(array $shape, int $seed): Buffers\Tensor { mt_srand($seed); $v = []; for ($i = 0; $i < array_product($shape); $i++) $v[] = mt_rand() / mt_getrandmax() - 0.5; return Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $shape); }
[$T, $H, $Hk, $D, $MAX] = [64, 4, 2, 128, 2048];
foreach ([DType::Float32, DType::BFloat16] as $cdt) {
    $I = ['q' => new Input('q', DType::Float32, [1, $T, $H * $D]), 'k' => new Input('k', DType::Float32, [1, $T, $Hk * $D]), 'v' => new Input('v', DType::Float32, [1, $T, $Hk * $D]),
        'kc' => new Input('kc', $cdt, [1, $MAX, $Hk, $D]), 'vc' => new Input('vc', $cdt, [1, $MAX, $Hk, $D]), 'pos' => new Input('pos', DType::Int64, [1])];
    $a = new AttentionKv($I['q'], new Cast($I['k'], $cdt), new Cast($I['v'], $cdt), $I['kc'], $I['vc'], $I['pos'], $H, $Hk, 1 / sqrt($D), 0, 'positions');
    [$o, $ko, $vo] = array_values($a->results);
    $g = new Graph(['o' => $o, 'kc' => $ko, 'vc' => $vo]);
    $caches = fn() => [(new Cast(rnd([1, $MAX, $Hk, $D], 7), $cdt))->compute(), (new Cast(rnd([1, $MAX, $Hk, $D], 8), $cdt))->compute()];
    foreach (Skein\backends()['ggml'] as $dev) {
        if (str_starts_with($dev, 'ggml-rpc')) continue;
        $p = new Project(backend: 'ggml', options: ['device' => $dev]);
        $worst = 0.0;
        foreach ([0, 1900, 300, 1500] as $r => $pos) {   // (one plan: the first run's length short, the next ones longer)
            [$kc, $vc] = $caches();
            $in = ['q' => rnd([1, $T, $H * $D], 10 + $r), 'k' => rnd([1, $T, $Hk * $D], 20 + $r), 'v' => rnd([1, $T, $Hk * $D], 30 + $r), 'kc' => $kc, 'vc' => $vc, 'pos' => Buffer::fromString(pack('q', $pos))->view(DType::Int64, [1])];
            $want = array_merge(...(new Project(backend: 'reference'))->compute($g, $in)[0]->jsonSerialize()[0]);
            $got = array_merge(...$p->compute($g, $in)[0]->to(CpuDevice::get())->jsonSerialize()[0]);
            foreach ($want as $j => $w) $worst = max($worst, is_nan($got[$j]) ? INF : abs($got[$j] - $w));
        }
        echo "{$cdt->name} $dev: ", $worst < ($cdt === Buffers\DType::BFloat16 ? 5e-2 : 2e-2) ? 'as the reference' : "differs by $worst", "\n"; // (BFloat16 5e-2: ggml-vulkan's flash attention over BFloat16 caches is 2.2e-2 from the reference, cut or whole: its numerics)
    }
}
?>
--EXPECTREGEX--
(Float32 ggml-[a-z]+:\d+: as the reference\n)+(BFloat16 ggml-[a-z]+:\d+: as the reference\n?)+
