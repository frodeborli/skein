--TEST--
ggml, compiler 4 (item 1 on the flat batch): a graph bounded by withDimensions() whose decomposition needs the count the bound leaves free (gated_delta_rule's tokens where the device does not claim it: dk 8) runs on plans per count instead, and gives the reference's numbers at every count; a count of 1 after larger ones runs on its own plan, not on the bound's (before: "the number of tokens of gated_delta_rule() must be known", and a count of 1 refused by the bound's plan as outside 2 .. N)
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../slots.inc';
use Buffers\DType;
use Skein\{GatedDeltaRule, Graph, Input};
[$Hk, $Hv, $dk, $dv] = [2, 2, 8, 8];
$in = fn(string $n, array $s) => new Input($n, DType::Float32, $s);
[$o, $s2] = array_values((new GatedDeltaRule($in('q', [1, 'tokens', $Hk, $dk]), $in('k', [1, 'tokens', $Hk, $dk]), $in('v', [1, 'tokens', $Hv, $dv]), $in('g', [1, 'tokens', $Hv]), $in('b', [1, 'tokens', $Hv]), $in('s', [1, $Hv, $dk, $dv])))->results);
$g = (new Graph(['o' => $o, 's' => $s2]))->withDimensions(['tokens' => 16]);
$args = fn(int $t) => ['q' => slots_rand([1, $t, $Hk, $dk], DType::Float32, 1), 'k' => slots_rand([1, $t, $Hk, $dk], DType::Float32, 2), 'v' => slots_rand([1, $t, $Hv, $dv], DType::Float32, 3),
    'g' => slots_t(array_map(fn($x) => $x * 0.5 - 0.6, slots_flat(slots_rand([1, $t, $Hv], DType::Float32, 4))), [1, $t, $Hv], DType::Float32),
    'b' => slots_t(array_map(fn($x) => $x * 0.4 + 0.5, slots_flat(slots_rand([1, $t, $Hv], DType::Float32, 5))), [1, $t, $Hv], DType::Float32), 's' => slots_rand([1, $Hv, $dk, $dv], DType::Float32, 6)];
foreach (Skein\backends()['ggml'] as $dev) {
    if (!str_starts_with($dev, 'ggml-cpu') && !str_starts_with($dev, 'ggml-cuda')) continue;
    $p = new Skein\Project(backend: 'ggml', options: ['device' => $dev], matmulPrecision: 'highest');
    $worst = 0.0;
    foreach ([5, 12, 1, 7, 1] as $t) {
        $want = array_map('slots_flat', (new Skein\Project(backend: 'reference'))->compute($g, $args($t)));
        $got = array_map('slots_flat', $p->compute($g, $args($t)));
        foreach ([0, 1] as $j) foreach ($got[$j] as $i => $x) $worst = max($worst, abs($x - $want[$j][$i]));
    }
    echo preg_replace('/:\d+$/', '', $dev), ": counts 5, 12, 1, 7, 1 ", $worst <= 1e-4 ? 'as the reference' : sprintf('OFF by %.2e', $worst), "\n";
    // a program the bound plans once (no decomposition needs the count): a count of 1 after 5 on the plan of its own
    $h = (new Graph(['y' => new Skein\Add(new Skein\Mul($in('x', [1, 'tokens', 4]), 2.0), 1.0)]))->withDimensions(['tokens' => 16]);
    $ok = true;
    foreach ([5, 1, 9, 1] as $t) { $x = slots_rand([1, $t, 4], DType::Float32, 7); $y = slots_flat($p->compute($h, ['x' => $x])[0]); $ok = $ok && count($y) === 4 * $t; foreach (slots_flat($x) as $i => $v) $ok = $ok && abs($y[$i] - ($v * 2 + 1)) < 1e-6; }
    echo preg_replace('/:\d+$/', '', $dev), ": a bounded plan's counts 5, 1, 9, 1 ", $ok ? 'right' : 'WRONG', "\n";
}
?>
--EXPECTREGEX--
(ggml-c(pu|uda): counts 5, 12, 1, 7, 1 as the reference\nggml-c(pu|uda): a bounded plan's counts 5, 1, 9, 1 right\n?)+
