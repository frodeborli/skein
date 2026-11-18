--TEST--
placement keeps weights, tables and optimizer state apart from the main work (simulated rig: a fast card, a slower card, the CPU): an embedding table looked up on the slower card and a training step's Adam state and Float32 weights updated there, when the fast card cannot hold everything; nothing apart when it can, or with keep_apart => false; the plan says so in plain words (placement()['explain'])
--SKIPIF--
<?php if (!extension_loaded('skein')) die('skip'); ?>
--ENV--
SKEIN_PROFILE=none
--INI--
memory_limit=-1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input};
use function Skein\grad;
use Skein\{Adamw, Cast, MatMul, Sum, Take};

function zeros(array $shape, DType $t = DType::Float32): Buffers\Tensor { return Buffer::fromString(str_repeat("\0", array_product($shape) * $t->byteSize()))->view($t, $shape); }
$sim = [
    'fast' => ['kind' => 'cuda', 'memory' => '24G', 'backend' => 'ggml', 'bw_gbps' => 900, 'link_gbps' => 24, 'matmul_gflops' => ['f32' => 30000, 'f16' => 60000, 'i8' => 60000]],
    'old' => ['kind' => 'vulkan', 'memory' => '8G', 'backend' => 'ggml', 'bw_gbps' => 250, 'link_gbps' => 12, 'matmul_gflops' => ['f32' => 4000, 'f16' => 4000, 'i8' => 4000]],
    'host' => ['kind' => 'cpu', 'memory' => '64G', 'backend' => 'ggml', 'bw_gbps' => 4, 'matmul_gflops' => ['f32' => 500, 'f16' => 100, 'i8' => 500]],
];
function show(Graph $g, array $devices, array $sim, array $more = []): void
{
    $p = (new Skein\Project(backend: 'auto', options: ['devices' => $devices, 'simulate' => $sim] + $more))->placement($g);
    echo implode(' > ', array_map(fn($s) => "{$s['device']}(" . implode(' ', array_map(fn($k, $n) => "$k:$n", array_keys($s['op_counts']), $s['op_counts'])) . ')', $p['stages'])), "\n";
    foreach ($p['explain'] as $line) echo '  ', preg_replace('/[0-9.]+ (us|ms|s)\b/', 'T', $line), "\n";
    foreach ($p['kept_apart'] as $k) echo '  kept apart: ', $k['name'] ?: '(a weight)', " {$k['role']} on {$k['target']}\n";
    if ($p['kept_apart']) echo '  faster than without: ', var_export($p['seconds'] < $p['without_kept_apart_seconds'], true), "\n";
}

echo "-- inference: a 128 MB embedding table given as an input, 12 layers of 4 MB (a lookup at the start: program-order stages already put it apart)\n";
$tok = new Input('tokens', DType::Int64, ['n']);
$table = new Input('embed', DType::Float32, [32768, 1024]);
$h = new Take($table, $tok, 0);
for ($i = 0; $i < 12; $i++) $h = new MatMul($h, zeros([1024, 1024])) + 1.0;
$g = (new Graph(['y' => $h]))->withDimensions(['n' => [1, 1, 8]]);
show($g, ['fast', 'old', 'host'], $sim);                                  // everything fits the fast card
show($g, ['fast' => '60M', 'old' => '1G'], $sim);                          // the layers fit it, the table does not
show($g, ['fast' => '60M', 'old' => '1G'], $sim, ['keep_apart' => false]); // program-order stages only

echo "-- training: 8 weights (Float32, used as Float16) with Adam, 4096 tokens\n";
$x = new Input('x', DType::Float32, [4096, 1024]);
$ws = [];
$h = $x;
for ($i = 0; $i < 8; $i++) { $ws["w$i"] = new Input("w$i", DType::Float32, [1024, 1024]); $h = new Cast(new MatMul($h, new Cast($ws["w$i"], DType::Float16)), DType::Float32); }
$loss = new Sum($h);
$gr = grad($loss, $ws);
$out = ['loss' => $loss];
$t = new Input('t', DType::Float32, []);
foreach ($ws as $n => $w) {
    [$out[$n], $out["m.$n"], $out["v.$n"]] = array_values((new Adamw($w, $gr[$n], new Input("m.$n", DType::Float32, [1024, 1024]), new Input("v.$n", DType::Float32, [1024, 1024]), $t))->results);
}
$g = new Graph($out);
show($g, ['fast', 'old', 'host'], $sim);
show($g, ['fast' => '400M', 'old', 'host'], $sim);                         // the fast card holds the work, not the state as well
show($g, ['fast' => '400M', 'old', 'host'], $sim, ['keep_apart' => false]);
?>
--EXPECT--
-- inference: a 128 MB embedding table given as an input, 12 layers of 4 MB (a lookup at the start: program-order stages already put it apart)
fast(add:12 matmul:12 take:1)
  The work runs on fast; estimated T per run.
  Nothing is kept on another device: everything fits on fast, the device estimated fastest for this program.
old(take:1) > fast(add:12 matmul:12)
  The work runs mostly on fast; estimated T per run.
  Nothing is kept on another device: keeping weights or state on old gives the same estimate as this plan (T per run).
old(take:1) > fast(add:12 matmul:12)
  The work runs mostly on fast; estimated T per run.
-- training: 8 weights (Float32, used as Float16) with Adam, 4096 tokens
fast(reshape:1 permute:15 broadcast_to:1 cast:47 sum:1 matmul:23 full:1 adamw:8)
  The work runs on fast; estimated T per run.
  Nothing is kept on another device: everything fits on fast, the device estimated fastest for this program.
old(cast:8) > fast(reshape:1 permute:15 broadcast_to:1 cast:31 sum:1 matmul:23 full:1) > old(cast:8 adamw:8)
  The work runs mostly on fast; estimated T per run.
  Training state 'w0' on old: 4.0 MB, updated there once per step (the gradient comes in, the new values go out).
  Training state 'w1' on old: 4.0 MB, updated there once per step (the gradient comes in, the new values go out).
  Training state 'w2' on old: 4.0 MB, updated there once per step (the gradient comes in, the new values go out).
  Training state 'w3' on old: 4.0 MB, updated there once per step (the gradient comes in, the new values go out).
  ... and 20 more of the same kind (96.0 MB for all 24 together).
  These live on old to leave memory for the main work; 32.0 MB moves between the devices per run, and the work done there once per step takes about T.
  Without keeping them there, the estimate is T per run.
  kept apart: w0 updated on old
  kept apart: w1 updated on old
  kept apart: w2 updated on old
  kept apart: w3 updated on old
  kept apart: w4 updated on old
  kept apart: w5 updated on old
  kept apart: w6 updated on old
  kept apart: w7 updated on old
  kept apart: m.w0 updated on old
  kept apart: v.w0 updated on old
  kept apart: m.w1 updated on old
  kept apart: v.w1 updated on old
  kept apart: m.w2 updated on old
  kept apart: v.w2 updated on old
  kept apart: m.w3 updated on old
  kept apart: v.w3 updated on old
  kept apart: m.w4 updated on old
  kept apart: v.w4 updated on old
  kept apart: m.w5 updated on old
  kept apart: v.w5 updated on old
  kept apart: m.w6 updated on old
  kept apart: v.w6 updated on old
  kept apart: m.w7 updated on old
  kept apart: v.w7 updated on old
  faster than without: true
old(reshape:1 permute:15 broadcast_to:1 cast:47 sum:1 matmul:23 full:1 adamw:8)
  The work runs on old; estimated T per run.
