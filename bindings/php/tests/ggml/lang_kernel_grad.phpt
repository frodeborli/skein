--TEST--
ggml-cuda (compiler round 4): the gradient through a SkeinLang loop made a generated kernel is its decomposition's: the standard library's
flashAttention with 'kernels' => true gives the gradients of q, k and v that it gives with 'kernels' => false. One query a head, not causal
(SkeinApp's chess model: q [n, 1, 64], k and v [n, 64, 64]), causal 40 over 40, and flashDecoding's shape. Before, the kernel node was
opaque to grad(): every gradient through it was 0, with no error
--SKIPIF--
<?php if (!extension_loaded('skein') || !isset(Skein\backends()['ggml'])) die('skip needs the ggml plugin');
$c = false; foreach (Skein\backends()['ggml'] as $d) if (str_starts_with($d, 'ggml-cuda')) $c = true; if (!$c) die('skip needs ggml-cuda');
if (!function_exists('Skein\lang\build')) die('skip needs SkeinLang'); ?>
--ENV--
SKEIN_PROFILE=none
--FILE--
<?php // SPDX-License-Identifier: MIT OR Apache-2.0
use Buffers\{Buffer, DType, CpuDevice};
use Skein\{Graph, Input, Mul, Project, Sum};
$cuda = ''; foreach (Skein\backends()['ggml'] as $d) if (!$cuda && str_starts_with($d, 'ggml-cuda')) $cuda = $d;
$T32 = fn(array $v, array $sh) => Buffer::fromString(pack('g*', ...$v))->view(DType::Float32, $sh);
$rnd = function (int $c, float $z) { $v = []; for ($i = 0; $i < $c; $i++) $v[] = sin($i * 0.731 + $z) * cos($i * 0.013 * $z); return $v; };
$host = fn($x) => array_values(unpack('g*', $x->to(CpuDevice::get())->buffer->toString()));
foreach ([
    'one query a head, not causal' => [2, 1, 64, 64, 'flashAttention(q, k, v)'],
    'causal, 40 queries over 40 keys' => [2, 40, 40, 16, 'flashAttention(q, k, v, causal: true, qtile: 8, ktile: 8)'],
    'flashDecoding, one query over 96 keys in 4 parts' => [2, 1, 96, 16, 'flashDecoding(q, k, v, chunks: 4, ktile: 8)'],
] as $what => [$n, $t, $s, $d, $call]) {
    $in = ['q' => $T32($rnd($n * $t * $d, 1.0), [$n, $t, $d]), 'k' => $T32($rnd($n * $s * $d, 2.0), [$n, $s, $d]), 'v' => $T32($rnd($n * $s * $d, 3.0), [$n, $s, $d]),
           'r' => $T32($rnd($n * $t * $d, 4.0), [$n, $t, $d])];
    $grads = function (bool $kernels) use ($n, $t, $s, $d, $call, $in, $cuda, $host) {
        $I = ['q' => new Input('q', DType::Float32, [$n, $t, $d]), 'k' => new Input('k', DType::Float32, [$n, $s, $d]), 'v' => new Input('v', DType::Float32, [$n, $s, $d])];
        $b = Skein\lang\build(__DIR__ . '/lang_kernel_grad.skein', $I, "skein 1;\n(q: f32[n, t, d], k: f32[n, s, d], v: f32[n, s, dv]) => $call\n", ['kernels' => $kernels]);
        $o = is_array($b['outputs']) ? array_values($b['outputs'])[0] : $b['outputs'];
        $g = new Graph(Skein\grad(new Sum(new Mul($o, new Input('r', DType::Float32, [$n, $t, $d]))), $I));
        return array_combine(array_keys($I), array_map($host, (new Project(backend: 'ggml', options: ['device' => $cuda], matmulPrecision: 'highest'))->compute($g, array_intersect_key($in, $g->inputs))));   // (a gradient that reads nothing of q: the inputs it reads)
    };
    $on = $grads(true); $off = $grads(false);
    $worst = 0.0; $zero = [];
    foreach ($off as $k => $v) {
        $sc = max(array_map('abs', $v)); $m = 0.0; foreach ($v as $i => $x) $m = max($m, abs($x - $on[$k][$i]));
        $worst = max($worst, $m / max($sc, 1e-30)); if (max(array_map('abs', $on[$k])) == 0.0) $zero[] = $k;
    }
    echo "$what: ", $zero ? 'the gradients of ' . implode(', ', $zero) . ' are 0' : ($worst <= 1e-4 ? "the gradients without the kernel's" : sprintf('%.3g apart', $worst)), "\n";
}
?>
--EXPECT--
one query a head, not causal: the gradients without the kernel's
causal, 40 queries over 40 keys: the gradients without the kernel's
flashDecoding, one query over 96 keys in 4 parts: the gradients without the kernel's
