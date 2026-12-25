--TEST--
placement (widen round 11): moving a value that lives on another device costs what moving it costs. An AdamW step whose weights and moments live
in the card's memory, with the card too small to hold them all (a cap of what the card holds for ggml and 416 MB): the plan keeps the update on the CPU, and its estimate now counts
the state going to the host and back every step (round 10: Qwen3-0.6B's step kept 7.5 GB of state on a CPU stage of 2 operations, 1.56 s a
run of hand-overs the estimate did not see). The same state in host memory costs no such move (only the input x's). SKEIN_PLACE_NO_HOME_COST=1: as before
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? []) || !in_array('ggml-cpu:0', Skein\backends()['ggml'] ?? [])) die('skip needs ggml-cuda:0 and ggml-cpu:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Adamw, Cast, Graph, Input, MatMul, Project, Sum};
use function Skein\grad;
$T = 4096; $D = 1024;
$z = fn(array $shape) => Buffer::fromString(str_repeat("\0", array_product($shape) * 4))->view(DType::Float32, $shape);
$x = new Input('x', DType::Float32, [$T, $D]);
$ws = []; $h = $x;
for ($i = 0; $i < 8; $i++) { $ws["w$i"] = new Input("w$i", DType::Float32, [$D, $D]); $h = new Cast(new MatMul($h, new Cast($ws["w$i"], DType::Float16)), DType::Float32); }
$gr = grad($loss = new Sum($h), $ws);
$out = ['loss' => $loss];
$t = new Input('t', DType::Float32, []);
foreach ($ws as $n => $w) [$out[$n], $out["m.$n"], $out["v.$n"]] = array_values((new Adamw($w, $gr[$n], new Input("m.$n", DType::Float32, [$D, $D]), new Input("v.$n", DType::Float32, [$D, $D]), $t))->results);
$g = new Graph($out);
$host = ['x' => $z([$T, $D]), 't' => Buffer::fromString(pack('g', 1))->view(DType::Float32, [])];
foreach ($ws as $n => $w) foreach ([$n, "m.$n", "v.$n"] as $k) $host[$k] = $z([$D, $D]);
$card = array_map(fn($v) => $v->to(new Skein\ggml\Device('ggml-cuda:0')), array_diff_key($host, ['t' => 1])) + ['t' => $host['t']];
$s = [];
// (cleanup 4) the cap is what the card holds for ggml (its fixed part and temporaries, measured: the stages' "workspace") and 416 MB for the plan,
// the plan's room under the 960M cap when ggml's part was counted as 544 MB
$ws = max(array_map(fn($st) => $st['target'] === 'ggml:ggml-cuda:0' ? $st['workspace'] : 0, (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0', 'ggml:ggml-cpu:0']]))->placement($g, $host)['stages']));
$cap = $ws + (416 << 20);
foreach (['card' => $card, 'host' => $host] as $where => $in) foreach ([0, 1] as $off) {
    putenv($off ? 'SKEIN_PLACE_NO_HOME_COST=1' : 'SKEIN_PLACE_NO_HOME_COST');
    // (compiler round 8, decision 45: the cap was 1G, which the plan's own figures fit whole: its values are laid out in 187 MB where the
    // estimate's walk counted 306 for the products alone; the update is kept on the CPU up to about 900M)
    $p = (new Project(backend: 'auto', options: ['devices' => ['ggml:ggml-cuda:0' => $cap, 'ggml:ggml-cpu:0']]))->placement($g, $in);
    $s[$where][$off] = $p['seconds'];
    if (!$off) echo "state in the $where's memory: the update ", $p['kept_apart'] ? 'kept on ' . $p['kept_apart'][0]['target'] : 'with the rest', "\n";
}
putenv('SKEIN_PLACE_NO_HOME_COST');
// 96 MB of state there and back: about 10 ms or more over the PCIe link
printf("state on the card: the estimate counts its moves: %s\n", var_export($s['card'][0] > $s['card'][1] + 0.005, true));
printf("state in host memory: less counted than on the card: %s\n", var_export($s['host'][0] - $s['host'][1] < $s['card'][0] - $s['card'][1] - 0.005, true));
?>
--EXPECT--
state in the card's memory: the update kept on ggml:ggml-cpu:0
state in the host's memory: the update kept on ggml:ggml-cpu:0
state on the card: the estimate counts its moves: true
state in host memory: less counted than on the card: true
