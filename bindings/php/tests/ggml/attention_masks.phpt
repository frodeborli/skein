--TEST--
ggml: attention() with causal = true and with a boolean mask runs as ggml's flash attention (round 86: both were declined and ran as the decomposition, about 30x slower on ggml-cuda), the causal mask made once per plan and shape: claimed under require_kernels on every device, within flash attention's tolerance of the reference (keys and values staged as Float16), over several runs; causal with fewer queries than keys (query i sees the keys up to i + S - Tq), a mask of [Tq, S], one broadcast over the heads [B, 1, Tq, S], both together, and a row that sees no key (NaN, as the reference; flash attention alone gives 0)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Attention, Graph, Input, Project};
$B = 2; $H = 4; $T = 7; $S = 9; $D = 64;
mt_srand(5);
$bools = fn(array $shape) => Buffer::fromString(implode('', array_map(fn() => mt_rand(0, 3) === 0 ? "\1" : "\0", range(1, array_product($shape)))))->view(DType::Bool, $shape);
$in = ['q' => nop_rand([$B, $H, $T, $D], 0.5), 'k' => nop_rand([$B, $H, $S, $D], 0.5), 'v' => nop_rand([$B, $H, $S, $D], 0.5)];
$q = new Input('q', DType::Float32, [$B, $H, $T, $D]); $k = new Input('k', DType::Float32, [$B, $H, $S, $D]); $v = new Input('v', DType::Float32, [$B, $H, $S, $D]);
$cases = [
    'causal' => [new Attention($q, $k, $v, causal: true), []],
    'mask [Tq, S]' => [new Attention($q, $k, $v, new Input('m', DType::Bool, [$T, $S])), ['m' => $bools([$T, $S])]],
    'mask [B, 1, Tq, S]' => [new Attention($q, $k, $v, new Input('m', DType::Bool, [$B, 1, $T, $S])), ['m' => $bools([$B, 1, $T, $S])]],
    'causal and a mask' => [new Attention($q, $k, $v, new Input('m', DType::Bool, [$T, $S]), causal: true), ['m' => $bools([$T, $S])]],
    'a row that sees no key' => [new Attention($q, $k, $v, new Input('m', DType::Bool, [$T, $S])), ['m' => Buffer::fromString(str_repeat("\1", $S) . substr($bools([$T - 1, $S])->buffer->toString(), 0))->view(DType::Bool, [$T, $S])]],
];
foreach ($cases as $what => [$a, $extra]) {
    $g = new Graph(['o' => $a]);
    $want = nop_flat((new Project(backend: 'reference'))->compute($g, $in + $extra)[0]);
    foreach (Skein\backends()['ggml'] as $d) {
        if (str_starts_with($d, 'ggml-rpc')) continue;
        $p = new Project(backend: 'ggml', options: ['device' => $d, 'require_kernels' => true]);
        try {
            $worst = 0.0;
            for ($run = 0; $run < 3; $run++) {
                $got = nop_flat($p->compute($g, $in + $extra)[0]);
                foreach ($got as $j => $x) $worst = max($worst, is_nan($x) || is_nan($want[$j]) ? (is_nan($x) && is_nan($want[$j]) ? 0 : INF) : abs($x - $want[$j]));
            }
            echo "$d $what: ", $worst < 4e-3 ? 'flash attention, within tolerance' : "differs by $worst", "\n";
        } catch (Throwable $e) { echo "$d $what: ", $e->getMessage(), "\n"; }
    }
}
?>
--EXPECTREGEX--
(ggml-[a-z]+:\d+ (causal|mask \[Tq, S\]|mask \[B, 1, Tq, S\]|causal and a mask|a row that sees no key): flash attention, within tolerance\n?)+
