--TEST--
ggml (compiler 4, item 1+4, regression): attention_kv of a flat token batch with Float32, Float16 and BFloat16 caches, a prompt's piece beside decode rows, both cache layouts, against the reference backend. On ggml-cuda the first sequence of two or more tokens goes through ggml's flash attention only where the decode rows and blocks are the plugin's own kernel (Float32 and Float16 caches); with BFloat16 caches it was left out of the blocks and its rows were never written (Qwen4-35B-A3B's first token after a prompt: wrong on the 3090, garbage on black)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../slots.inc';
use Buffers\DType;
use Skein\{AttentionKv, Cast, Graph, Input};
// a decode row at slot 0, a prompt's piece of 6 tokens from position 300 at slot 3, the spare row, 3 tokens from 2 at slot 1; 8 heads over 2 of 128
$lens = [1, 6, 0, 3]; $pos = [7, 300, 0, 2]; $slots = [0, 3, 4, 1];
$starts = [0]; foreach ($lens as $l) $starts[] = end($starts) + $l;
[$N, $R, $S, $H, $Hk, $D, $MAX] = [end($starts), count($lens), 5, 8, 2, 128, 600];
$devs = [];
foreach (Skein\backends()['ggml'] as $dv) if (str_starts_with($dv, 'ggml-cpu') || str_starts_with($dv, 'ggml-cuda')) $devs[preg_replace('/:\d+$/', '', $dv)] = $dv;
ksort($devs);
$x = ['q' => slots_rand([1, $N, $H * $D], DType::Float32, 10), 'k' => slots_rand([1, $N, $Hk * $D], DType::Float32, 11), 'v' => slots_rand([1, $N, $Hk * $D], DType::Float32, 12),
    'pos' => slots_i($pos), 'sl' => slots_i($slots), 'st' => slots_i($starts)];
foreach (['heads', 'positions'] as $lay) foreach ([DType::Float32, DType::Float16, DType::BFloat16] as $cdt) {
    $sh = $lay === 'heads' ? [$S, $Hk, $MAX, $D] : [$S, $MAX, $Hk, $D];
    $pool = fn(int $seed) => (new Skein\Project(backend: 'reference'))->compute(new Graph(['c' => new Cast(new Input('t', DType::Float32, $sh), $cdt)]), ['t' => slots_rand($sh, DType::Float32, $seed)])[0];
    $c = fn($e) => $cdt === DType::Float32 ? $e : new Cast($e, $cdt);
    [$o] = array_values((new AttentionKv(new Input('q', DType::Float32, [1, $N, $H * $D]), $c(new Input('k', DType::Float32, [1, $N, $Hk * $D])), $c(new Input('v', DType::Float32, [1, $N, $Hk * $D])),
        new Input('kp', $cdt, $sh), new Input('vp', $cdt, $sh), new Input('pos', DType::Int64, [$R]), $H, $Hk, null, 0, $lay, new Input('sl', DType::Int64, [$R]), starts: new Input('st', DType::Int64, [$R + 1])))->results);
    $g = new Graph(['o' => $o]);
    $args = fn() => $x + ['kp' => $pool(13), 'vp' => $pool(14)];
    $want = slots_flat((new Skein\Project(backend: 'reference'))->compute($g, $args())[0]);
    $off = [];
    foreach ($devs as $label => $dv) {
        $got = slots_flat((new Skein\Project(backend: 'ggml', options: ['device' => $dv]))->compute($g, $args())[0]);
        $e = 0.0; foreach ($got as $k => $y) $e = max($e, abs($y - $want[$k]) / (1 + abs($want[$k])));
        if ($e >= 3e-3) $off[] = sprintf('%s %.2g', $label, $e);
    }
    echo "$lay {$cdt->name}: ", $off ? 'OFF on ' . implode(', ', $off) : 'equal on ' . count($devs) . ' ggml devices', "\n";
}
echo 'devices: ', implode(', ', array_keys($devs)), "\n";
?>
--EXPECTF--
heads Float32: equal on %d ggml devices
heads Float16: equal on %d ggml devices
heads BFloat16: equal on %d ggml devices
positions Float32: equal on %d ggml devices
positions Float16: equal on %d ggml devices
positions BFloat16: equal on %d ggml devices
devices: ggml-cpu%s
