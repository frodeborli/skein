--TEST--
ggml-cuda: FlashAttention and FlashDecoding written in SkeinLang (the standard library's flashAttention and flashDecoding: query tiles in parallel, key tiles in a loop with the online softmax's state, the products of a tile inside) run as generated kernels (flashAttention one; flashDecoding one for the parts and two small ones that combine them) and give the attention operation's values (compiler round 3). Regressions: a product inside the kernel wrote over its own operand (its array had the operand pointers' name); the kernel had more operands than a ggml node takes (constants, offsets of tiles); Skein\lang\build() had no 'kernels' option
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
use Skein\{Graph, Input, Project, Attention, Reshape};
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$rnd = function (int $c, float $z) { $v = []; for ($i = 0; $i < $c; $i++) $v[] = sin($i * 0.731 + $z) * cos($i * 0.013 * $z); return $v; };
$host = fn($x) => array_values(unpack('g*', $x->to(CpuDevice::get())->buffer->toString()));
foreach ([
    'flashAttention, 6 heads over 3, 32 queries over 48 keys, tiles of 8' => [6, 3, 32, 48, 16, 'flashAttention(q, k, v, qtile: 8, ktile: 8)', false],
    'flashAttention, causal' => [6, 3, 32, 48, 16, 'flashAttention(q, k, v, causal: true, qtile: 8, ktile: 8)', true],
    'flashDecoding, 6 heads over 2, one query over 96 keys in 4 parts' => [6, 2, 1, 96, 16, 'flashDecoding(q, k, v, chunks: 4, ktile: 8)', false],
] as $what => [$hq, $hk, $t, $s, $d, $call, $causal]) {
    $src = "skein 1;\n(q: f32[hq, t, d], k: f32[hk, s, d], v: f32[hk, s, dv]) => $call\n";
    $mk = fn() => ['q' => new Input('q', DType::Float32, [$hq, $t, $d]), 'k' => new Input('k', DType::Float32, [$hk, $s, $d]), 'v' => new Input('v', DType::Float32, [$hk, $s, $d])];
    $b = Skein\lang\build(__DIR__ . '/flash_attention_kernel.skein', $mk(), $src, ['kernels' => true]);
    $gk = new Graph(['o' => is_array($b['outputs']) ? array_values($b['outputs'])[0] : $b['outputs']]);
    $i2 = $mk();
    $ga = new Graph(['o' => new Attention(new Reshape($i2['q'], [1, $hq, $t, $d]), new Reshape($i2['k'], [1, $hk, $s, $d]), new Reshape($i2['v'], [1, $hk, $s, $d]), causal: $causal)]);
    $in = ['q' => $T32($rnd($hq * $t * $d, 1.0), [$hq, $t, $d]), 'k' => $T32($rnd($hk * $s * $d, 2.0), [$hk, $s, $d]), 'v' => $T32($rnd($hk * $s * $d, 3.0), [$hk, $s, $d])];
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $got = $host($p->compute($gk, $in)[0]);
    $n = 0; foreach ($p->stats($gk)['plans'] as $pl) $n = max($n, $pl['backend_info']['gen_kernels'] ?? 0);
    $ref = $host((new Project(backend: 'reference'))->compute($ga, $in)[0]);
    $m = 0.0; foreach ($got as $i => $x) $m = max($m, abs($x - $ref[$i]));
    // (flashDecoding: its combine of the parts is fused into kernels of its own, or not with SKEIN_FUSE=0: only the loop's kernel is counted on)
    echo "$what: ", str_starts_with($what, 'flashDecoding') ? ($n >= 1 ? 'the parts in a generated kernel' : 'no generated kernel') : "$n generated kernel" . ($n === 1 ? '' : 's'), $m <= 2e-5 ? ", the attention operation's values" : ", $m from the attention operation", "\n";
}
?>
--EXPECT--
flashAttention, 6 heads over 3, 32 queries over 48 keys, tiles of 8: 1 generated kernel, the attention operation's values
flashAttention, causal: 1 generated kernel, the attention operation's values
flashDecoding, 6 heads over 2, one query over 96 keys in 4 parts: the parts in a generated kernel, the attention operation's values
