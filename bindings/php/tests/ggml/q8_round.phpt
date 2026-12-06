--TEST--
ggml-cuda (ternary round 2): the Q8_1 cast read as Float32 (what MMQ's Q4_K and Q5_K products of more than 8 rows read) is ggml-cuda's quantisation to Q8_0 and its dequantisation, in one kernel of the plugin: d = amax / 127 (Float32), q = roundf(x * (1 / d)), q times d held as Float16. The host's evaluation of that arithmetic gives the same bits, for blocks of zeros, of one value, of values at half-integer multiples of d and of random values
--SKIPIF--
<?php if (!extension_loaded('skein') || !in_array('ggml-cuda:0', Skein\backends()['ggml'] ?? [], true)) die('skip needs ggml-cuda:0'); ?>
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
require __DIR__ . '/../named_ops.inc';
use Buffers\{Buffer, DType};
use Skein\{Graph, Input, Project};
use Skein\Cast;

function f32(float $v): float { return unpack('g', pack('g', $v))[1]; }
/* Float32 to Float16, round to nearest even (normal range: the values here) */
function to_half(float $v): float
{
    if ($v == 0.0) return 0.0;
    $sc = 2 ** (floor(log(abs($v), 2)) - 10);
    if (abs($v) / $sc >= 2048) $sc *= 2; elseif (abs($v) / $sc < 1024) $sc /= 2;
    $r = $v / $sc; $f = floor($r); $d = $r - $f;
    return ($d > 0.5 || ($d == 0.5 && fmod($f, 2) != 0) ? $f + 1 : $f) * $sc;
}

$T = 24; $K = 2048;
mt_srand(7);
$x = [];
for ($i = 0; $i < $T * $K; $i++) $x[] = f32((mt_rand() / mt_getrandmax() - 0.5) * 2 ** mt_rand(-6, 4));
for ($i = 0; $i < 32; $i++) { $x[$i] = 0.0; $x[32 + $i] = $i === 5 ? -3.25 : 0.0; $x[64 + $i] = f32(($i - 16 + 0.5) * 127 / 31.5); }   // (zeros; one value; half-integer steps)
$want = [];
foreach (array_chunk($x, 32) as $b) {
    $amax = max(array_map('abs', $b));
    $d = f32($amax / 127); $id = $d ? f32(1 / $d) : 0.0; $dh = to_half($d);
    foreach ($b as $v) $want[] = f32(round(f32($v * $id)) * $dh);
}
$in = new Input('x', DType::Float32, [$T, $K]);
$g = new Graph(['y' => new Cast(new Cast($in, 'q8_1'), DType::Float32)]);
$p = new Project(backend: 'ggml', options: ['device' => 'ggml-cuda:0'], numerics: 'llama.cpp');
$got = nop_flat($p->compute($g, ['x' => Buffer::fromString(pack('g*', ...$x))->view(DType::Float32, [$T, $K])])[0]);
$n = 0;
foreach ($want as $i => $v) if ($got[$i] !== $v) $n++;
echo $n ? "$n values are not the host's bits\n" : "the host's bits\n";
?>
--EXPECT--
the host's bits
