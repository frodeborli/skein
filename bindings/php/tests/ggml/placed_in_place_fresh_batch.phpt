--TEST--
placement + ggml (compiler 4): a placed run whose states are written into their own memory, with a batch made new for every run (a
Trainer's step: a loader's host tensors), searches its binding for those results once, not at every run: what it searches for is the
destinations and the inputs at their addresses, which a new batch does not change. The chess model's step searched at every step, 0.17 ms
of its host time on the 3090. A state handed over under another's name is still found again, with the right results
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cpu:0'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
$n = 4;
$x = []; $outs = []; $buf = [];
$b = new Input('batch', DType::Float32, [4]);
for ($i = 0; $i < $n; $i++) {
    $x["s$i"] = new Input("s$i", DType::Float32, [4]);
    $outs["s$i"] = $x["s$i"] * 0.5 + $b;
    $buf["s$i"] = Buffer::fromString(pack('g*', $i + 1, 2, 3, 4))->view(DType::Float32, [4]);
}
$g = new Graph($outs);
$p = new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cpu:0']]);
$want = [];
foreach ($buf as $k => $t) $want[$k] = array_map(fn($v) => (float)$v, $t->jsonSerialize());
$searches = function () use ($p, $g) { preg_match_all('/"in_place_searches":(\d+)/', json_encode($p->stats($g)), $m); return array_sum(array_map('intval', $m[1])); };
$step = function (array $into, float $c) use ($p, $g, &$want, $buf) {
    $batch = Buffer::fromString(pack('g*', $c, $c, $c, $c))->view(DType::Float32, [4]);   /* (a new host tensor each run) */
    $p->computeInto($g, $into, $into + ['batch' => $batch]);
    foreach ($into as $name => $t) { $k = array_search($t, $buf, true); $want[$k] = array_map(fn($v) => $v * 0.5 + $c, $want[$k]); }
};
$step($buf, 1.0); $step($buf, 1.0);   /* (the first run finds the pairs, the second finds them the same) */
$s0 = $searches();
echo $s0 >= 1 ? "the first runs searched\n" : "no search counted\n";
for ($r = 0; $r < 5; $r++) $step($buf, 1.0 + $r);
echo $searches() === $s0 ? "five runs with new batches: no search again\n" : "five runs with new batches: " . ($searches() - $s0) . " searches\n";
$swapped = $buf; [$swapped['s0'], $swapped['s1']] = [$buf['s1'], $buf['s0']];
$step($swapped, 2.0);
echo $searches() > $s0 ? "a state under another's name: searched again\n" : "a state under another's name: not searched\n";
$ok = true;
foreach ($buf as $k => $t) foreach ($t->jsonSerialize() as $e => $v) $ok = $ok && abs($v - $want[$k][$e]) < 1e-5;
echo $ok ? "every state as computed\n" : "a state is wrong\n";
?>
--EXPECT--
the first runs searched
five runs with new batches: no search again
a state under another's name: searched again
every state as computed
