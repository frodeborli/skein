--TEST--
ggml-cuda: a generated kernel the device does not run is named in the plan (compiler round 4). FlashAttention in SkeinLang with tiles of 128 x 64 keeps more in its group of threads than the device gives a group: the backend refuses the kernel and the attention runs as its operations, right values, several times slower, and nothing said so. Now Project::stats() has it under kernels_declined with the reason and explain() lists it, by the id SKEIN_KERNEL_DECLINE takes; a kernel declined with SKEIN_KERNEL_DECLINE is named the same way; with tiles that fit nothing is named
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
[$hq, $hk, $t, $s, $d] = [2, 2, 128, 128, 64];
$in = ['q' => $T32($rnd($hq * $t * $d, 1.0), [$hq, $t, $d]), 'k' => $T32($rnd($hk * $s * $d, 2.0), [$hk, $s, $d]), 'v' => $T32($rnd($hk * $s * $d, 3.0), [$hk, $s, $d])];
$mk = fn() => ['q' => new Input('q', DType::Float32, [$hq, $t, $d]), 'k' => new Input('k', DType::Float32, [$hk, $s, $d]), 'v' => new Input('v', DType::Float32, [$hk, $s, $d])];
$i2 = $mk();
$ref = $host((new Project(backend: 'reference'))->compute(new Graph(['o' => new Attention(new Reshape($i2['q'], [1, $hq, $t, $d]), new Reshape($i2['k'], [1, $hk, $s, $d]), new Reshape($i2['v'], [1, $hk, $s, $d]))]), $in)[0]);
foreach (['tiles of 128 x 64' => [128, 64, ''], 'tiles of 16 x 16' => [16, 16, ''], 'tiles of 16 x 16, declined by SKEIN_KERNEL_DECLINE' => [16, 16, 'all']] as $what => [$qt, $kt, $decline]) {
    putenv("SKEIN_KERNEL_DECLINE=$decline");
    $src = "skein 1;\n(q: f32[hq, t, d], k: f32[hk, s, d], v: f32[hk, s, dv]) => flashAttention(q, k, v, qtile: $qt, ktile: $kt)\n";
    $b = Skein\lang\build(__DIR__ . '/kernel_refused_memory.skein', $mk(), $src, ['kernels' => true]);
    $g = new Graph(['o' => is_array($b['outputs']) ? array_values($b['outputs'])[0] : $b['outputs']]);
    $p = new Project(backend: 'ggml', options: ['device' => $cuda]);
    $got = $host($p->compute($g, $in)[0]);
    $n = 0; $named = [];
    foreach ($p->stats($g)['plans'] as $pl) { $n = max($n, $pl['backend_info']['gen_kernels'] ?? 0); foreach ($pl['kernels_declined'] ?? [] as $x) $named[] = $x; }
    $m = 0.0; foreach ($got as $i => $x) $m = max($m, abs($x - $ref[$i]));
    // (the loop's kernel is the one of scans: when it is refused, fusion makes kernels of its operations, counted too)
    $loop = 0; foreach ($named as [$text]) if (str_contains($text, 'from <std>')) $loop++;
    echo "$what: ", $loop ? 'no generated kernel of the loop' : ($n >= 1 ? 'the loop in a generated kernel' : 'no generated kernel'), $m <= 2e-3 ? ", the attention operation's values" : ", $m from the attention operation", "\n";
    foreach ($named as [$text, $count]) {
        if (!str_contains($text, 'from <std>')) continue;   // (the loop's kernel; fusion's groups of what is around it are named too when they are declined)
        $text = preg_replace(['/generated kernel [0-9a-f]{8} is declined/', '/^generated kernel [0-9a-f]{8} \(.*\) on ggml: /', '/\d+ bytes/', '/ggml-cuda:\d+ has \d+/'], ['generated kernel <id> is declined', 'generated kernel <id> (...) on ggml: ', 'N bytes', 'the device has M'], $text);
        echo "  stats: $count: $text\n";
    }
    $ex = $p->explain($g);
    echo "  explain: ", preg_match('/Generated kernels that run as their operations.*\n    generated kernel [0-9a-f]{8} \(/', $ex) ? 'lists it by its id' : 'lists none', "\n";
}
?>
--EXPECT--
tiles of 128 x 64: no generated kernel of the loop, the attention operation's values
  stats: 1: generated kernel <id> (...) on ggml: a generated kernel: it needs N bytes of shared memory a group, the device has M
  explain: lists it by its id
tiles of 16 x 16: the loop in a generated kernel, the attention operation's values
  explain: lists none
tiles of 16 x 16, declined by SKEIN_KERNEL_DECLINE: no generated kernel of the loop, the attention operation's values
  stats: 1: generated kernel <id> (...) on ggml: generated kernel <id> is declined (SKEIN_KERNEL_DECLINE)
  explain: lists it by its id
