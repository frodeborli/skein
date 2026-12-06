--TEST--
ggml-cuda: a synthetic mixture of experts in the model's form (ids [1, T * k] from the router, Q8_1 activation, 64 experts, 8 chosen a token, Float16 and Q5_0 weights, matmulPrecision 'highest', 32, 128 and 512 tokens): the placement's estimate scales with the tokens and the memory the compiled stage holds is 0.5 to 1 times it (the memory gate's rule; archs round 6: the emulated-product extra counted the gathered experts: 0.3 of held), 'highest' products of 128 tokens do not overrun ggml's context (the plan's tensor count was one short), and more than 1023 chosen experts in one row do not abort ggml-cuda's id helper
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip the ggml plugin is not loaded');
if (!in_array('ggml-cuda:0', Skein\backends()['ggml'], true)) die('skip no ggml-cuda:0'); ?>
--INI--
memory_limit=2G
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project, Quantized, Take, Cast, Reshape, Permute, MatMul};
[$E, $O, $I, $k] = [64, 512, 256, 8];
$bytes = '';
for ($b = 0; $b < $E * $O * $I / 32; $b++) {   /* Q5_0 blocks */
    $bytes .= pack('v', 0x2400 + ($b % 16)) . pack('V', (0x9E3779B1 * ($b + 1)) & 0xFFFFFFFF);
    for ($j = 0; $j < 16; $j++) $bytes .= chr(($b * 7 + $j * 13) & 0xFF);
}
$est = [];
foreach (['f16', 'q5_0'] as $kind) foreach ([32, 128, 512] as $T) {
    $w = $kind === 'f16' ? Buffer::fromString(str_repeat("\0", $E * $O * $I * 2))->view(DType::Float16, [$E, $O, $I])
        : new Quantized(Buffer::fromString($bytes)->view(DType::UInt8, [strlen($bytes)]), 'q5_0', [$E, $O, $I]);
    $ids = new Input('ids', DType::Int32, [1, $T * $k]) + 0;   /* (computed, as a router's) */
    $g = new Permute(new Cast(new Take($w, $ids, 0), DType::Float32), [0, 1, 3, 2]);
    $graph = new Graph(['y' => new MatMul(new Cast(new Cast(new Input('x', DType::Float32, [1, $T * $k, 1, $I]), 'q8_1'), DType::Float32), $g)]);
    $in = ['x' => Buffer::fromString(pack('f*', ...array_map(fn($i) => sin($i) / 4, range(0, $T * $k * $I - 1))))->view(DType::Float32, [1, $T * $k, 1, $I]),
           'ids' => Buffer::fromString(pack('l*', ...array_map(fn($i) => ($i * 5 + 1) % $E, range(0, $T * $k - 1))))->view(DType::Int32, [1, $T * $k])];
    $p = new Project(backend: 'auto', matmulPrecision: 'highest', options: ['devices' => ['ggml:ggml-cuda:0']]);
    $p->compute($graph, $in);
    $pl = $p->placement($graph, $in);
    $s = $pl['stages'][0]; $r = $pl['ran'][0];
    $e = $s['weights'] + $s['state'] + $s['activations'];
    $held = $r['backend_bytes'] + $s['state'];   /* (as the memory gate counts it: the backend's weights and compute buffer, and the caller's inputs and results) */
    $est[$kind][$T] = $e;
    echo "$kind $T tokens: held / estimate ", $held / $e >= 0.5 && $held / $e <= 1.0 ? 'within 0.5 .. 1' : sprintf('OUTSIDE (%.2f)', $held / $e), "\n";
}
foreach ($est as $kind => $e) echo "$kind: the estimate grows with the tokens: ", $e[128] > $e[32] ? 'yes' : 'no', "\n";
?>
--EXPECT--
f16 32 tokens: held / estimate within 0.5 .. 1
f16 128 tokens: held / estimate within 0.5 .. 1
f16 512 tokens: held / estimate within 0.5 .. 1
q5_0 32 tokens: held / estimate within 0.5 .. 1
q5_0 128 tokens: held / estimate within 0.5 .. 1
q5_0 512 tokens: held / estimate within 0.5 .. 1
f16: the estimate grows with the tokens: yes
q5_0: the estimate grows with the tokens: yes
