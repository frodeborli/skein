--TEST--
ggml (compiler 4, item 1+4): attention_kv of a flat token batch of one token (the pass of a lone decoding sequence, at the spare row's side and among empty sequences), both cache layouts, Float32 and Float16 caches (a Float32 key cast to the pool: set_rows converts it), the output and both pools against the reference backend. On ggml-cuda a pass of one token is one decode row of the token itself, without the gathers, the blocks and the output rows of a larger pass
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../slots.inc';
use Buffers\DType;
use Skein\{AttentionKv, Cast, Graph, Input};
// three sequences, one token among them: at slot 2, position 77; the spare row is slot 4
$lens = [0, 1, 0]; $pos = [0, 77, 0]; $slots = [4, 2, 4];
$starts = [0]; foreach ($lens as $l) $starts[] = end($starts) + $l;
[$N, $R, $S, $H, $Hk, $D, $MAX] = [end($starts), count($lens), 5, 8, 2, 128, 300];
$devs = [];
foreach (Skein\backends()['ggml'] as $dv) if (str_starts_with($dv, 'ggml-cpu') || str_starts_with($dv, 'ggml-cuda')) $devs[preg_replace('/:\d+$/', '', $dv)] = $dv;
ksort($devs);
$x = ['q' => slots_rand([1, $N, $H * $D], DType::Float32, 20), 'k' => slots_rand([1, $N, $Hk * $D], DType::Float32, 21), 'v' => slots_rand([1, $N, $Hk * $D], DType::Float32, 22),
    'pos' => slots_i($pos), 'sl' => slots_i($slots), 'st' => slots_i($starts)];
foreach (['heads', 'positions'] as $lay) foreach ([DType::Float32, DType::Float16] as $cdt) {
    $sh = $lay === 'heads' ? [$S, $Hk, $MAX, $D] : [$S, $MAX, $Hk, $D];
    $pool = fn(int $seed) => (new Skein\Project(backend: 'reference'))->compute(new Graph(['c' => new Cast(new Input('t', DType::Float32, $sh), $cdt)]), ['t' => slots_rand($sh, DType::Float32, $seed)])[0];
    $c = fn($e) => $cdt === DType::Float32 ? $e : new Cast($e, $cdt);
    [$o, $kp, $vp] = array_values((new AttentionKv(new Input('q', DType::Float32, [1, $N, $H * $D]), $c(new Input('k', DType::Float32, [1, $N, $Hk * $D])), $c(new Input('v', DType::Float32, [1, $N, $Hk * $D])),
        new Input('kp', $cdt, $sh), new Input('vp', $cdt, $sh), new Input('pos', DType::Int64, [$R]), $H, $Hk, null, 0, $lay, new Input('sl', DType::Int64, [$R]), starts: new Input('st', DType::Int64, [$R + 1])))->results);
    $g = new Graph(['o' => $o, 'kp' => $kp, 'vp' => $vp]);
    $args = fn() => $x + ['kp' => $pool(23), 'vp' => $pool(24)];
    $want = array_map('slots_flat', (new Skein\Project(backend: 'reference'))->compute($g, $args()));
    $off = [];
    foreach ($devs as $label => $dv) {
        $got = array_map('slots_flat', (new Skein\Project(backend: 'ggml', options: ['device' => $dv]))->compute($g, $args()));
        foreach ($want as $r => $w) {
            $e = 0.0; foreach ($got[$r] as $k => $y) $e = max($e, abs($y - $w[$k]) / (1 + abs($w[$k])));
            if ($e >= 3e-3) $off[] = sprintf('%s %s %.2g', $label, ['o', 'kp', 'vp'][$r], $e);
        }
    }
    echo "$lay {$cdt->name}: ", $off ? 'OFF on ' . implode(', ', $off) : 'equal on ' . count($devs) . ' ggml devices', "\n";
}
echo 'devices: ', implode(', ', array_keys($devs)), "\n";
?>
--EXPECTF--
heads Float32: equal on %d ggml devices
heads Float16: equal on %d ggml devices
positions Float32: equal on %d ggml devices
positions Float16: equal on %d ggml devices
devices: ggml-cpu%s
