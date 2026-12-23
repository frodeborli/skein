--TEST--
ggml (generated kernels): a product inside a loop over tiles is computed a BLOCK of results a thread (compiler round 11: rows x columns of neighbouring results together, an operand's element read once for the block's row or column; each result still the sum over the inner dimension in order): the standard library's flashAttention with tiles of 11 queries and 13 keys of dimension 30 (products of 11 x 13 over 30 and 11 x 30 over 13: blocks that end past the product's edge) gives the same bits with blocks of 2 x 2, 4 x 4, 3 x 2, 1 x 4, 4 x 1 and 8 x 8, and by the rule, as with a result a thread (SKEIN_KERNEL_BLOCK=1x1), and the values of the attention operation; Float16 values without the matrix units the same
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda') || (str_starts_with($d, 'ggml-vulkan') && getenv('SKEIN_PHPT_VULKAN_KERNELS'))) $c = true; if (!$c) die('skip needs a device with generated kernels');
if (!function_exists('Skein\lang\build')) die('skip needs SkeinLang'); ?>
--ENV--
SKEIN_FUSE=0
SKEIN_PROFILE=none
SKEIN_VULKAN_KERNELS=1
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Project, Attention, Reshape, Cast};
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$rnd = function (int $c, float $z) { $v = []; for ($i = 0; $i < $c; $i++) $v[] = sin($i * 0.731 + $z) * cos($i * 0.013 * $z); return $v; };
$bytes = fn($x) => $x->to(CpuDevice::get())->buffer->toString();
$run = function (string $dev, string $src, array $shapes, array $in, array $env) {
    foreach ($env as $k => $v) putenv("$k=$v");
    $ins = []; foreach ($shapes as $nm => $sh) $ins[$nm] = new Input($nm, DType::Float32, $sh);
    $b = Skein\lang\build(__DIR__ . '/kernel_product_blocks.skein', $ins, $src, ['kernels' => true]);
    $g = new Graph(['o' => is_array($b['outputs']) ? array_values($b['outputs'])[0] : $b['outputs']]);
    $p = new Project(backend: 'ggml', options: ['device' => $dev]);
    $got = $p->compute($g, $in)[0];
    foreach ($env as $k => $v) putenv($k);
    $n = 0; foreach ($p->stats($g)['plans'] as $pl) $n = max($n, $pl['backend_info']['gen_kernels'] ?? 0);
    return [$got, $n];
};
[$hq, $hk, $t, $s, $d] = [4, 2, 22, 39, 30];
$shapes = ['q' => [$hq, $t, $d], 'k' => [$hk, $s, $d], 'v' => [$hk, $s, $d]];
$in = ['q' => $T32($rnd($hq * $t * $d, 1.0), [$hq, $t, $d]), 'k' => $T32($rnd($hk * $s * $d, 2.0), [$hk, $s, $d]), 'v' => $T32($rnd($hk * $s * $d, 3.0), [$hk, $s, $d])];
foreach (Skein\backends()['ggml'] as $dev) {
    if (!str_starts_with($dev, 'ggml-cuda') && !(str_starts_with($dev, 'ggml-vulkan') && getenv('SKEIN_PHPT_VULKAN_KERNELS'))) continue;
    foreach (['Float32' => ['flashAttention(q, k, v, causal: true, qtile: 11, ktile: 13)', [], 2e-5], 'Float16 values, no matrix units' => ['f32(flashAttention(f16(q), f16(k), f16(v), causal: true, qtile: 11, ktile: 13))', ['SKEIN_KERNEL_NO_UNITS' => '1'], 2e-3]] as $what => [$call, $env, $tol]) {
        $src = "skein 1;\n(q: f32[hq, t, d], k: f32[hk, s, d], v: f32[hk, s, dv]) => $call\n";
        [$one, $n1] = $run($dev, $src, $shapes, $in, $env + ['SKEIN_KERNEL_BLOCK' => '1x1']);
        $same = []; $kernels = [$n1];
        foreach (['2x2', '4x4', '3x2', '1x4', '4x1', '8x8', 'the rule'] as $blk) {
            [$got, $n] = $run($dev, $src, $shapes, $in, $blk === 'the rule' ? $env : $env + ['SKEIN_KERNEL_BLOCK' => $blk]);
            $kernels[] = $n;
            if ($bytes($got) !== $bytes($one)) $same[] = "$blk DIFFERS";
        }
        $i2 = []; foreach ($shapes as $nm => $sh) $i2[$nm] = new Input($nm, DType::Float32, $sh);
        $h = fn($x) => $what === 'Float32' ? $x : new Cast(new Cast($x, DType::Float16), DType::Float32);
        $ga = new Graph(['o' => new Attention($h(new Reshape($i2['q'], [1, $hq, $t, $d])), $h(new Reshape($i2['k'], [1, $hk, $s, $d])), $h(new Reshape($i2['v'], [1, $hk, $s, $d])), causal: true)]);
        $ref = array_values(unpack('g*', $bytes((new Project(backend: 'reference'))->compute($ga, $in)[0])));
        $m = 0.0; foreach (array_values(unpack('g*', $bytes($one))) as $i => $x) $m = max($m, abs($x - $ref[$i]));
        echo preg_replace('/:\d+$/', '', $dev), ", $what: ", $same ? implode(', ', $same) : 'every block the same bits as a result a thread', '; ', implode(' ', array_unique($kernels)), ' generated kernel each; ', $m <= $tol ? 'the values of the attention operation' : "$m from the attention operation", "\n";
    }
}
?>
--EXPECTREGEX--
((ggml-(cuda|vulkan), Float32: every block the same bits as a result a thread; 1 generated kernel each; the values of the attention operation
ggml-(cuda|vulkan), Float16 values, no matrix units: every block the same bits as a result a thread; 1 generated kernel each; the values of the attention operation
?)+)
