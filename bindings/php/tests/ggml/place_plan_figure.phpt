--TEST--
placement (compiler round 8, decision 45): the working memory a placement fits a budget with is the compiled plan's own, to the byte. The stage is prepared as it will be compiled (its decompositions made, its generated kernels formed) and its backend begins its compile (the plan made and laid out, no memory taken): that plan's figure is the stage's. Before, the figure was a check translation's of the stage before fusion: another graph (no generated kernel, none of the plugin's own CUDA operations, the default options), 10.0 MiB against 9.0 held for a VAE decoder, 97.5 MB against 90.2 for a UNet, and a card budget between the two cut the model in two. A budget of exactly what the plan says it needs holds the whole graph on the card
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda'); ?>
--INI--
memory_limit=-1
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_FUSE=1
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Add, Mul, Sigmoid, Softmax, Tanh, Where, Less, MatMul};
$H = 1024; $T = 256;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$x = new Input('x', DType::Float32, [$T, $H]); $r = new Input('r', DType::Float32, [$T, $H]);
$w = $T32(array_map(fn($i) => sin($i * 0.013) / 8, range(0, $H * $H - 1)), [$H, $H]);
// a product, a chain a kernel is generated for, and a select over 262144 values (one operation of the plugin's own on ggml-cuda, a concatenation and a gather in a check translation)
$u = new Add(new Tanh(new MatMul($x, $w)), $r);
$gate = new Softmax(new Mul($u, new Sigmoid(new Mul($u, 1.702))), -1);
$g = new Graph(['y' => new Where(new Less($r, $x), $gate, new Mul($r, 0.5))]);
$in = ['x' => $T32(array_map(fn($i) => sin($i * 0.731), range(0, $T * $H - 1)), [$T, $H]), 'r' => $T32(array_map(fn($i) => cos($i * 0.37), range(0, $T * $H - 1)), [$T, $H])];
$host = fn($t) => array_values(unpack('g*', $t->to(CpuDevice::get())->buffer->toString()));
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$ref = $host((new Project(backend: 'reference'))->compute($g, $in)[0]);
$close = function (array $out) use ($ref) { $m = 0.0; foreach ($out as $i => $v) $m = max($m, abs($v - $ref[$i]) / max(1.0, abs($ref[$i]))); return $m <= 1e-4 ? 'as the reference' : "$m from the reference"; };
$on = fn(array $pl) => array_values(array_filter($pl['stages'], fn($s) => $s['target'] === "ggml:$cuda"));

$p = new Project(backend: 'auto', options: ['devices' => ["ggml:$cuda", 'ggml:ggml-cpu:0']]);
$before = $on($p->placement($g, $in));
echo "before a run: ", count($before), " stage on the card, its temporary memory a ", $before[0]['temporary_source'], "\n";
echo "result ", $close($host($p->compute($g, $in)[0])), "\n";
$k = 0; foreach ($p->stats($g)['plans'] as $pl) foreach ($pl['stage_info'] ?? [] as $s) $k = max($k, $s['gen_kernels'] ?? 0);
echo "generated kernels in the plan: ", $k > 0 ? "yes" : "no", "\n";
$after = $on($p->placement($g));
echo "after: ", $after[0]['temporary_source'], "\n";
$d = $after[0]['temporary_guess'] - $after[0]['temporary'];
echo "the plan's figure before it was compiled is what it holds: ", $d === 0 ? "yes" : "no: guess " . $after[0]['temporary_guess'] . ", measured " . $after[0]['temporary'], "\n";
echo "and what placement() said before the run: ", $before[0]['temporary'] === $after[0]['temporary'] ? "yes" : "no: " . $before[0]['temporary'] . " against " . $after[0]['temporary'], "\n";

// a budget of exactly what the stage holds (weights, state, working memory, and what the backend keeps for itself): the whole graph on the card
// (cleanup 4) what the backend keeps is the device's fixed part and temporaries as they are now (the stage's "fixed" and "temporaries": the run
// measured its temporaries, and the plan's "workspace" is the figure it was made with, before), as a new plan counts them
$need = $after[0]['weights'] + $after[0]['state'] + $after[0]['activations'] + $after[0]['temporaries'] + $after[0]['fixed'];
foreach ([0 => 'exactly what the plan holds', -(1 << 20) => '1 MiB less'] as $delta => $what) {
    $q = new Project(backend: 'auto', options: ['devices' => ["ggml:$cuda" => (string)($need + $delta), 'ggml:ggml-cpu:0']]);
    $out = $host($q->compute($g, $in)[0]);
    $st = $q->placement($g)['stages'];
    $cpu = count(array_filter($st, fn($s) => $s['target'] !== "ggml:$cuda"));
    echo "a card budget of $what: ", $cpu ? "part of it on the CPU" : "all of it on the card", ", result ", $close($out), "\n";
}
?>
--EXPECT--
before a run: 1 stage on the card, its temporary memory a guess
result as the reference
generated kernels in the plan: yes
after: measured
the plan's figure before it was compiled is what it holds: yes
and what placement() said before the run: yes
a card budget of exactly what the plan holds: all of it on the card, result as the reference
a card budget of 1 MiB less: part of it on the CPU, result as the reference
