--TEST--
ggml-cuda: partial tiles (decision 42) in generated kernels: the standard library's flashAttention and flashDecoding at lengths that are no multiples of their tiles (n % t of 1 and of t - 1, fewer than a tile), Float32 and Float16 (the matrix units' blocks past a short tile's edge), give the attention operation's values. Run under compute-sanitizer memcheck before a change to the tile loops is marked ready: every read of a short tile is inside its operand
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda');
if (!function_exists('Skein\lang\build')) die('skip needs SkeinLang'); ?>
--ENV--
SKEIN_FUSE_MEASURE=0
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Attention, Reshape, Cast};
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$rnd = function (int $c, float $z) { $v = []; for ($i = 0; $i < $c; $i++) $v[] = sin($i * 0.731 + $z) * cos($i * 0.013 * $z); return $v; };
$host = fn($x) => array_values(unpack('g*', $x->to(CpuDevice::get())->buffer->toString()));
// tiles of 8: lengths of n % 8 == 1 and n % 8 == 7 on both sides (a short tile of one element, and one element short of a tile)
foreach ([
    'flashAttention, 33 queries (8 x 4 + 1) over 47 keys (8 x 5 + 7)' => [6, 3, 33, 47, 16, 'flashAttention(q, k, v, qtile: 8, ktile: 8)', false, 'f32'],
    'flashAttention, causal, 33 over 47' => [6, 3, 33, 47, 16, 'flashAttention(q, k, v, causal: true, qtile: 8, ktile: 8)', true, 'f32'],
    'flashAttention, 31 queries (8 x 3 + 7) over 49 keys (8 x 6 + 1)' => [6, 3, 31, 49, 16, 'flashAttention(q, k, v, qtile: 8, ktile: 8)', false, 'f32'],
    'flashAttention, causal, 31 over 49' => [6, 3, 31, 49, 16, 'flashAttention(q, k, v, causal: true, qtile: 8, ktile: 8)', true, 'f32'],
    'flashAttention, Float16 (the matrix units), causal, 33 over 47' => [6, 3, 33, 47, 16, 'f32(flashAttention(f16(q), f16(k), f16(v), causal: true, qtile: 8, ktile: 8))', true, 'f16'],
    'flashAttention, Float16, 31 over 49' => [6, 3, 31, 49, 16, 'f32(flashAttention(f16(q), f16(k), f16(v), qtile: 8, ktile: 8))', false, 'f16'],
    'flashAttention, 7 queries over 9 keys (fewer than a tile; a tile and one)' => [6, 3, 7, 9, 16, 'flashAttention(q, k, v, causal: true, qtile: 8, ktile: 8)', true, 'f32'],
    'flashDecoding, one query over 97 keys in 4 parts (25, 25, 25, 22: tiles 8, 8, 8, 1 and 8, 8, 6)' => [6, 2, 1, 97, 16, 'flashDecoding(q, k, v, chunks: 4, ktile: 8)', false, 'f32'],
    'flashDecoding, one query over 95 keys in 4 parts (24, 24, 24, 23: the last tile 7)' => [6, 2, 1, 95, 16, 'flashDecoding(q, k, v, chunks: 4, ktile: 8)', false, 'f32'],
    'flashDecoding, Float16, 97 keys' => [6, 2, 1, 97, 16, 'f32(flashDecoding(f16(q), f16(k), f16(v), chunks: 4, ktile: 8))', false, 'f16'],
] as $what => [$hq, $hk, $t, $s, $d, $call, $causal, $dt]) {
    $src = "skein 1;\n(q: f32[hq, t, d], k: f32[hk, s, d], v: f32[hk, s, dv]) => $call\n";
    $mk = fn() => ['q' => new Input('q', DType::Float32, [$hq, $t, $d]), 'k' => new Input('k', DType::Float32, [$hk, $s, $d]), 'v' => new Input('v', DType::Float32, [$hk, $s, $d])];
    $b = Skein\lang\build(__DIR__ . '/partial_tiles_kernels.skein', $mk(), $src, ['kernels' => true]);
    $gk = new Graph(['o' => is_array($b['outputs']) ? array_values($b['outputs'])[0] : $b['outputs']]);
    $i2 = $mk();
    $h = fn($x) => $dt === 'f16' ? new Cast(new Cast($x, DType::Float16), DType::Float32) : $x;   // (the reference on the same Float16 values)
    $ga = new Graph(['o' => new Attention($h(new Reshape($i2['q'], [1, $hq, $t, $d])), $h(new Reshape($i2['k'], [1, $hk, $s, $d])), $h(new Reshape($i2['v'], [1, $hk, $s, $d])), causal: $causal)]);
    $in = ['q' => $T32($rnd($hq * $t * $d, 1.0), [$hq, $t, $d]), 'k' => $T32($rnd($hk * $s * $d, 2.0), [$hk, $s, $d]), 'v' => $T32($rnd($hk * $s * $d, 3.0), [$hk, $s, $d])];
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $got = $host($p->compute($gk, $in)[0]);
    $n = 0; foreach ($p->stats($gk)['plans'] as $pl) $n = max($n, $pl['backend_info']['gen_kernels'] ?? 0);
    $ref = $host((new Project(backend: 'reference'))->compute($ga, $in)[0]);
    $m = 0.0; foreach ($got as $i => $x) $m = max($m, abs($x - $ref[$i]));
    $tol = $dt === 'f16' ? 2e-3 : 2e-5;
    // (one key tile and a short one: the key loop is two bodies and no loop, and a product outside a loop keeps a kernel of its own: its values only)
    echo "$what: ", str_contains($what, 'fewer than a tile') ? 'computed' : ($n >= 1 ? 'generated kernels' : 'no generated kernel'), count($got) === count($ref) && $m <= $tol ? ", the attention operation's values" : ", $m from the attention operation", "\n";
}
?>
--EXPECT--
flashAttention, 33 queries (8 x 4 + 1) over 47 keys (8 x 5 + 7): generated kernels, the attention operation's values
flashAttention, causal, 33 over 47: generated kernels, the attention operation's values
flashAttention, 31 queries (8 x 3 + 7) over 49 keys (8 x 6 + 1): generated kernels, the attention operation's values
flashAttention, causal, 31 over 49: generated kernels, the attention operation's values
flashAttention, Float16 (the matrix units), causal, 33 over 47: generated kernels, the attention operation's values
flashAttention, Float16, 31 over 49: generated kernels, the attention operation's values
flashAttention, 7 queries over 9 keys (fewer than a tile; a tile and one): computed, the attention operation's values
flashDecoding, one query over 97 keys in 4 parts (25, 25, 25, 22: tiles 8, 8, 8, 1 and 8, 8, 6): generated kernels, the attention operation's values
flashDecoding, one query over 95 keys in 4 parts (24, 24, 24, 23: the last tile 7): generated kernels, the attention operation's values
flashDecoding, Float16, 97 keys: generated kernels, the attention operation's values
